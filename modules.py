from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F


class DEDM(nn.Module):
    """Diagnostic Evidence Distribution Module (paper Eqs. 4--13)."""

    def __init__(self, num_states: int = 4, uncertainty_weight: float = 0.01):
        super().__init__()
        if num_states < 2:
            raise ValueError("num_states must be at least 2")
        self.num_states = num_states
        self.uncertainty_weight = uncertainty_weight
        self.register_buffer("state_axis", torch.linspace(0.0, 1.0, num_states))

    def forward(self, logits: torch.Tensor) -> dict[str, torch.Tensor]:
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        prob = alpha / alpha.sum(dim=-1, keepdim=True)
        strength = (prob * self.state_axis).sum(dim=-1)
        uncertainty = self.num_states / alpha.sum(dim=-1)
        reliable = strength * (1.0 - uncertainty)
        return {"evidence": evidence, "alpha": alpha, "prob": prob,
                "strength": strength, "uncertainty": uncertainty, "z": reliable}

    def loss(self, logits: torch.Tensor, ordinal_scores: torch.Tensor) -> dict[str, torch.Tensor]:
        """DEDM loss for already calibrated ordinal scores in [0, 1].

        Fit calibration quantiles on positive training labels only. Apply the
        same frozen quantiles to every split before calling this method.
        Structural zero labels remain zero (the absent-state target).
        """
        out = self(logits)
        if ordinal_scores.shape != logits.shape[:-1]:
            raise ValueError("ordinal_scores must match logits without its state dimension")
        if logits.shape[-1] != self.num_states:
            raise ValueError("last logits dimension must equal num_states")
        scores = ordinal_scores.to(device=logits.device, dtype=logits.dtype)
        if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("ordinal_scores must be finite and in [0, 1]")
        scaled = scores * (self.num_states - 1)
        lower = scaled.floor().long()
        upper = scaled.ceil().long()
        upper_weight = scaled - lower.to(scaled.dtype)
        target = torch.zeros_like(out["prob"])
        target.scatter_add_(-1, lower.unsqueeze(-1), (1.0 - upper_weight).unsqueeze(-1))
        target.scatter_add_(-1, upper.unsqueeze(-1), upper_weight.unsqueeze(-1))
        state_loss = -(target * out["prob"].clamp_min(1e-8).log()).sum(-1).mean()
        uncertainty_loss = out["uncertainty"].mean()
        return {"loss": state_loss + self.uncertainty_weight * uncertainty_loss,
                "state_loss": state_loss, "uncertainty_loss": uncertainty_loss, **out}


@torch.no_grad()
def fit_ordinal_quantiles(train_soft_concepts: torch.Tensor) -> torch.Tensor:
    """Fit per-concept Q0/Q25/Q50/Q75 using positive training labels only.

    Input shape [training samples, concepts]. Save the returned [concepts, 4]
    tensor and reuse it unchanged for training, validation and test. Duplicate
    nodes and concepts without positive labels are rejected, as in the audited
    Q75 experiment, rather than silently inventing a calibration rule.
    """
    if train_soft_concepts.ndim != 2 or not train_soft_concepts.is_floating_point():
        raise ValueError("train_soft_concepts must be a floating-point [N, C] tensor")
    if not torch.isfinite(train_soft_concepts).all() or ((train_soft_concepts < 0) | (train_soft_concepts > 1)).any():
        raise ValueError("training labels must be finite and in [0, 1]")
    qs = train_soft_concepts.new_tensor([0.0, 0.25, 0.5, 0.75])
    knots = []
    for concept in range(train_soft_concepts.shape[1]):
        values = train_soft_concepts[:, concept]
        positive = values[values > 0]
        if positive.numel() == 0:
            raise ValueError(f"concept {concept} has no positive training labels")
        q = torch.quantile(positive, qs)
        if not torch.all(q[1:] > q[:-1]):
            raise ValueError(f"concept {concept} has repeated quantile nodes: {q.tolist()}")
        knots.append(q)
    if not knots:
        raise ValueError("at least one concept is required")
    return torch.stack(knots)


@torch.no_grad()
def calibrate_ordinal_scores(soft_concepts: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """Apply frozen training quantiles; 0 and values <= Q0 map to 0, >= Q75 to 1."""
    if soft_concepts.ndim != 2 or not soft_concepts.is_floating_point():
        raise ValueError("soft_concepts must be a floating-point [N, C] tensor")
    if knots.shape != (soft_concepts.shape[1], 4):
        raise ValueError("knots must have shape [C, 4]")
    knots = knots.to(device=soft_concepts.device, dtype=soft_concepts.dtype)
    if not torch.isfinite(soft_concepts).all() or ((soft_concepts < 0) | (soft_concepts > 1)).any():
        raise ValueError("soft_concepts must be finite and in [0, 1]")
    if not torch.isfinite(knots).all() or not torch.all(knots[:, 1:] > knots[:, :-1]):
        raise ValueError("quantile nodes must be finite and strictly increasing")
    scores = torch.zeros_like(soft_concepts)
    for concept in range(soft_concepts.shape[1]):
        values, q = soft_concepts[:, concept], knots[concept]
        for j in range(3):
            inside = (values >= q[j]) & (values < q[j + 1])
            fraction = (values[inside] - q[j]) / (q[j + 1] - q[j])
            scores[inside, concept] = (j + fraction) / 3.0
        scores[values >= q[3], concept] = 1.0
        scores[values <= q[0], concept] = 0.0
    return scores


@dataclass
class DGCRConfig:
    hidden_dim: int = 64
    dropout: float = 0.1
    max_abs_residual: float = 0.08
    topk: int = 5
    uncertainty_power: float = 0.5


class DGCR(nn.Module):
    """Decision-Guided Concept Refinement (paper Eqs. 14--22)."""

    def __init__(self, num_concepts: int, class_concept: torch.Tensor,
                 config: DGCRConfig | None = None):
        super().__init__()
        self.config = config or DGCRConfig()
        association = torch.as_tensor(class_concept, dtype=torch.float32)
        if association.ndim != 2 or association.shape[1] != num_concepts:
            raise ValueError("class_concept must have shape [num_classes, num_concepts]")
        self.register_buffer("class_concept", F.normalize(association, dim=1))
        num_classes, hidden = association.shape[0], self.config.hidden_dim
        input_dim = 2 * num_concepts + num_classes
        self.router = nn.Sequential(nn.Linear(input_dim, hidden), nn.GELU(),
                                    nn.LayerNorm(hidden), nn.Dropout(self.config.dropout),
                                    nn.Linear(hidden, num_concepts))
        self.gate = nn.Sequential(nn.Linear(input_dim, max(1, hidden // 2)), nn.GELU(),
                                  nn.Linear(max(1, hidden // 2), 1), nn.Sigmoid())

    def forward(self, z: torch.Tensor, uncertainty: torch.Tensor,
                class_prob: torch.Tensor) -> dict[str, torch.Tensor]:
        probability = class_prob.detach()
        routing = torch.cat((z, uncertainty, probability), dim=1)
        direction = probability @ self.class_concept
        direction = direction - direction.mean(dim=1, keepdim=True)
        sparse = torch.tanh(self.router(routing)) * direction
        keep = min(self.config.topk, sparse.shape[1])
        threshold = sparse.abs().topk(keep, dim=1).values[:, -1:]
        sparse = sparse * (sparse.abs() >= threshold)
        sparse = sparse - sparse.mean(dim=1, keepdim=True)
        reliability = (1.0 - uncertainty.clamp(0, 1)).pow(self.config.uncertainty_power)
        gate = self.gate(routing)
        residual = self.config.max_abs_residual * gate * reliability * sparse
        residual = residual.clamp(-self.config.max_abs_residual, self.config.max_abs_residual)
        return {"z_refined": (z + residual).clamp(0.0, 1.0), "residual": residual,
                "gate": gate, "diagnostic_direction": direction}

    def config_dict(self) -> dict:
        return asdict(self.config)


class DACI:
    """Post-hoc Decision-Aware Concept Intervention (paper Eqs. 23--28)."""

    def __init__(self, low_quantile: float = 0.1, high_quantile: float = 0.9):
        if not 0 <= low_quantile < high_quantile <= 1:
            raise ValueError("expected 0 <= low_quantile < high_quantile <= 1")
        self.low_quantile, self.high_quantile = low_quantile, high_quantile
        self.low_anchor: torch.Tensor | None = None
        self.high_anchor: torch.Tensor | None = None

    def fit(self, train_z_refined: torch.Tensor) -> "DACI":
        self.low_anchor = torch.quantile(train_z_refined.detach(), self.low_quantile, dim=0)
        self.high_anchor = torch.quantile(train_z_refined.detach(), self.high_quantile, dim=0)
        return self

    @staticmethod
    def _margin(logits: torch.Tensor, predicted: torch.Tensor) -> torch.Tensor:
        selected = logits.gather(1, predicted[:, None]).squeeze(1)
        mask = F.one_hot(predicted, logits.shape[1]).bool()
        other = logits.masked_fill(mask, -torch.inf).logsumexp(dim=1)
        return selected - other

    @torch.no_grad()
    def explain(
        self,
        z_refined: torch.Tensor,
        uncertainty: torch.Tensor,
        classifier,
    ) -> dict[str, torch.Tensor]:
        if self.low_anchor is None or self.high_anchor is None:
            raise RuntimeError("call fit(train_z_refined) before explain")
    
        base_logits = classifier(z_refined)
        predicted = base_logits.argmax(dim=1)
        base_margin = self._margin(base_logits, predicted)
    
        reliability = (1.0 - uncertainty.clamp(0, 1)).sqrt()
        presence, absence = [], []
    
        for concept in range(z_refined.shape[1]):
            low, high = z_refined.clone(), z_refined.clone()
            current = z_refined[:, concept]
    
            low_anchor = self.low_anchor[concept].to(current)
            high_anchor = self.high_anchor[concept].to(current)
    
            low_target = torch.minimum(current, low_anchor)
            high_target = torch.maximum(current, high_anchor)
    
            low[:, concept] = (
                current + reliability[:, concept] * (low_target - current)
            )
            high[:, concept] = (
                current + reliability[:, concept] * (high_target - current)
            )
    
            presence.append(
                (base_margin - self._margin(classifier(low), predicted)).clamp_min(0)
            )
            absence.append(
                (base_margin - self._margin(classifier(high), predicted)).clamp_min(0)
            )
    
        return {
            "prediction": predicted,
            "logits": base_logits,
            "presence_support": torch.stack(presence, dim=1),
            "absence_support": torch.stack(absence, dim=1),
        }
