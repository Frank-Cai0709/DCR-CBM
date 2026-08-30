"""Compact end-to-end DCR-CBM model."""

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .modules import DEDM, DGCR, DGCRConfig


@dataclass
class DCRConfig:
    input_dim: int
    num_concepts: int
    num_classes: int
    num_states: int = 4
    cbl_hidden_dim: int = 512
    uncertainty_weight: float = 0.01


class DCRCBM(nn.Module):
    def __init__(self, config: DCRConfig):
        super().__init__()
        self.config = config
        self.cbl = nn.Sequential(nn.Linear(config.input_dim, config.cbl_hidden_dim), nn.ReLU(),
                                 nn.Linear(config.cbl_hidden_dim,
                                           config.num_concepts * config.num_states))
        self.dedm = DEDM(config.num_states, config.uncertainty_weight)
        self.classifier = nn.Linear(config.num_concepts, config.num_classes)
        self.dgcr: DGCR | None = None
        self.register_buffer("concept_mean", torch.zeros(1, config.num_concepts))
        self.register_buffer("concept_std", torch.ones(1, config.num_concepts))

    def evidence(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.cbl(features).view(-1, self.config.num_concepts, self.config.num_states)
        return {"concept_logits": logits, **self.dedm(logits)}

    def normalized_classifier(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier((z - self.concept_mean) / self.concept_std)

    def attach_dgcr(self, config: DGCRConfig | None = None) -> None:
        association = self.classifier.weight.detach() / self.concept_std.squeeze(0)
        self.dgcr = DGCR(self.config.num_concepts, association, config).to(self.concept_mean.device)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.evidence(features)
        initial_logits = self.normalized_classifier(out["z"])
        if self.dgcr is None:
            return {**out, "z_refined": out["z"], "logits": initial_logits}
        refined = self.dgcr(out["z"], out["uncertainty"], initial_logits.softmax(dim=1))
        return {**out, **refined, "logits": self.normalized_classifier(refined["z_refined"])}

    def checkpoint(self) -> dict:
        return {"config": asdict(self.config), "state_dict": self.state_dict(),
                "dgcr_config": None if self.dgcr is None else self.dgcr.config_dict()}
