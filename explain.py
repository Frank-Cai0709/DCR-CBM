import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dcr_cbm import DACI, DCRCBM, DCRConfig, DGCRConfig


def rank_candidates(presence, absence, predicted, membership, top_k=3):
    """Joint rank with exclusive class eligibility; ties follow concept order."""
    if presence.ndim != 2 or absence.shape != presence.shape:
        raise ValueError("presence and absence must have shape [N, C]")
    if predicted.shape != (presence.shape[0],):
        raise ValueError("predicted must have shape [N]")
    if membership.ndim != 2 or membership.shape[1] != presence.shape[1]:
        raise ValueError("membership must have shape [classes, concepts]")
    if not torch.isfinite(presence).all() or not torch.isfinite(absence).all():
        raise ValueError("support scores must be finite")
    if top_k < 1 or ((predicted < 0) | (predicted >= membership.shape[0])).any():
        raise ValueError("invalid top_k or predicted class")
    membership = membership.to(device=presence.device, dtype=torch.bool)
    predicted = predicted.to(device=presence.device, dtype=torch.long)
    target = membership[predicted]
    competitor = ~target & membership.any(dim=0).unsqueeze(0)
    pre = presence.masked_fill(~target, -torch.inf)
    ab = absence.masked_fill(~competitor, -torch.inf)
    score = torch.maximum(pre, ab)
    order = score.argsort(dim=1, descending=True, stable=True)
    direction = ab > pre
    rows = []
    for i in range(presence.shape[0]):
        selected = []
        for c in order[i].tolist():
            if len(selected) == top_k or not torch.isfinite(score[i, c]):
                break
            selected.append({"concept_id": c,
                             "direction": "absence" if bool(direction[i, c]) else "presence",
                             "score": float(score[i, c])})
        rows.append(selected)
    return rows


def load_mapping(path, num_classes, num_concepts):
    mapping = json.loads(path.read_text(encoding="utf-8"))
    names, classes, raw = mapping["concept_names"], mapping["class_names"], mapping["membership"]
    if len(names) != num_concepts or len(classes) != num_classes:
        raise ValueError("mapping names do not match checkpoint dimensions")
    if len(set(names)) != len(names) or len(set(classes)) != len(classes):
        raise ValueError("class and concept names must be unique")
    if len(raw) != num_classes or any(len(row) != num_concepts for row in raw):
        raise ValueError("membership dimensions do not match checkpoint")
    if any(x not in (0, 1, False, True) for row in raw for x in row):
        raise ValueError("membership values must be 0 or 1")
    return names, classes, torch.tensor(raw, dtype=torch.bool)


def main():
    parser = argparse.ArgumentParser(description="DACI class-qualified concept ranking")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True,
                        help="JSON class_names, concept_names and membership matrix in model order")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("outputs/daci.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = DCRCBM(DCRConfig(**checkpoint["config"])).to(device)
    if checkpoint["dgcr_config"] is not None:
        model.attach_dgcr(DGCRConfig(**checkpoint["dgcr_config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    names, classes, membership = load_mapping(args.mapping, model.config.num_classes, model.config.num_concepts)
    with np.load(args.data, allow_pickle=False) as raw:
        train_x = torch.as_tensor(raw["train_features"], dtype=torch.float32, device=device)
        test_x = torch.as_tensor(raw["test_features"], dtype=torch.float32, device=device)
    with torch.no_grad():
        train_out, test_out = model(train_x), model(test_x)
    daci = DACI().fit(train_out["z_refined"])
    result = daci.explain(test_out["z_refined"], test_out["uncertainty"], model.normalized_classifier)
    ranked = rank_candidates(result["presence_support"], result["absence_support"], result["prediction"], membership, args.top_k)
    rows = []
    for i, selected in enumerate(ranked):
        for item in selected:
            item["concept"] = names[item["concept_id"]]
        pred = int(result["prediction"][i])
        rows.append({"sample": i, "prediction": pred, "predicted_class": classes[pred],
                     "top_candidates": selected})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
