from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dcr_cbm import DCRCBM, DCRConfig, DGCRConfig
from dcr_cbm.modules import fit_ordinal_quantiles, calibrate_ordinal_scores


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensors(path: Path, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    raw = np.load(path)
    result = {}
    for split in ("train", "val", "test"):
        result[split] = {
            "features": torch.as_tensor(raw[f"{split}_features"], dtype=torch.float32, device=device),
            "concepts": torch.as_tensor(raw[f"{split}_concepts"], dtype=torch.float32, device=device),
            "labels": torch.as_tensor(raw[f"{split}_labels"], dtype=torch.long, device=device),
        }
    return result


def batches(size: int, batch_size: int, device: torch.device):
    for index in torch.randperm(size, device=device).split(batch_size):
        yield index


@torch.no_grad()
def accuracy(model: DCRCBM, split: dict[str, torch.Tensor]) -> float:
    return float((model(split["features"])["logits"].argmax(1) == split["labels"]).float().mean())


def keep_best(model, score, best):
    if best is None or score > best[0]:
        return score, copy.deepcopy(model.state_dict())
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DCR-CBM from frozen image features")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/dcr_cbm.pt"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--dgcr_epochs", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--cbl_lr", type=float, default=1e-4)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--dgcr_lr", type=float, default=5e-4)
    parser.add_argument("--num_states", type=int, default=4)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    data = tensors(args.data, device)
    train = data["train"]
    # Fit once on training soft labels only. Never refit on validation or test.
    ordinal_quantiles = fit_ordinal_quantiles(train["concepts"])
    for values in data.values():
        values["ordinal_scores"] = calibrate_ordinal_scores(
            values["concepts"], ordinal_quantiles
        )
    config = DCRConfig(input_dim=train["features"].shape[1],
                       num_concepts=train["concepts"].shape[1],
                       num_classes=int(max(x["labels"].max().item() for x in data.values())) + 1,
                       num_states=args.num_states)
    model = DCRCBM(config).to(device)

    # Stage 1a: learn graded concept evidence with the DEDM objective.
    optimizer = torch.optim.AdamW(model.cbl.parameters(), lr=args.cbl_lr, weight_decay=1e-4)
    best = None
    for _ in range(args.epochs):
        model.train()
        for idx in batches(len(train["labels"]), args.batch_size, device):
            logits = model.cbl(train["features"][idx]).view(-1, config.num_concepts, config.num_states)
            loss = model.dedm.loss(logits, train["ordinal_scores"][idx])["loss"]
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_logits = model.cbl(data["val"]["features"]).view(-1, config.num_concepts, config.num_states)
            score = -float(model.dedm.loss(val_logits, data["val"]["ordinal_scores"])["loss"])
        best = keep_best(model.cbl, score, best)
    model.cbl.load_state_dict(best[1])

    # Stage 1b: fit the diagnostic classifier on frozen reliable concepts.
    for parameter in model.cbl.parameters(): parameter.requires_grad_(False)
    with torch.no_grad():
        evidence = {split: model.evidence(values["features"]) for split, values in data.items()}
        model.concept_mean.copy_(evidence["train"]["z"].mean(0, keepdim=True))
        model.concept_std.copy_(evidence["train"]["z"].std(0, keepdim=True).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.head_lr, weight_decay=1e-4)
    best = None
    for _ in range(args.epochs):
        model.classifier.train()
        for idx in batches(len(train["labels"]), args.batch_size, device):
            loss = F.cross_entropy(model.normalized_classifier(evidence["train"]["z"][idx]), train["labels"][idx])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval(); best = keep_best(model.classifier, accuracy(model, data["val"]), best)
    model.classifier.load_state_dict(best[1])

    # Stage 2: freeze the diagnostic baseline and train only DGCR.
    for parameter in model.classifier.parameters(): parameter.requires_grad_(False)
    model.attach_dgcr(DGCRConfig(topk=min(5, config.num_concepts)))
    optimizer = torch.optim.AdamW(model.dgcr.parameters(), lr=args.dgcr_lr, weight_decay=1e-4)
    counts = torch.bincount(train["labels"], minlength=config.num_classes).float()
    class_weight = (counts.sum() / counts.clamp_min(1)); class_weight /= class_weight.mean()
    best = None
    for _ in range(args.dgcr_epochs):
        model.dgcr.train()
        for idx in batches(len(train["labels"]), args.batch_size, device):
            z, u, y = evidence["train"]["z"][idx], evidence["train"]["uncertainty"][idx], train["labels"][idx]
            initial = model.normalized_classifier(z)
            detail = model.dgcr(z, u, initial.softmax(1))
            logits = model.normalized_classifier(detail["z_refined"])
            true = logits.gather(1, y[:, None])
            other = logits.masked_fill(F.one_hot(y, config.num_classes).bool(), -1e9).max(1, keepdim=True).values
            loss = (F.cross_entropy(logits, y, weight=class_weight)
                    + 0.08 * F.relu(0.15 - (true - other)).mean()
                    + 0.01 * detail["residual"].abs().mean())
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.dgcr.parameters(), 5.0); optimizer.step()
        model.eval(); best = keep_best(model.dgcr, accuracy(model, data["val"]), best)
    model.dgcr.load_state_dict(best[1]); model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = model.checkpoint()
    payload.update({"ordinal_quantiles": ordinal_quantiles.detach().cpu(),
                    "ordinal_calibration": "positive train labels: Q0/Q25/Q50/Q75",
                    "seed": args.seed, "validation_accuracy": accuracy(model, data["val"]),
                    "test_accuracy": accuracy(model, data["test"])})
    torch.save(payload, args.output)
    print(json.dumps({"checkpoint": str(args.output), "validation_accuracy": payload["validation_accuracy"],
                      "test_accuracy": payload["test_accuracy"]}, indent=2))


if __name__ == "__main__":
    main()
