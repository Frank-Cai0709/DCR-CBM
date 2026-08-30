"""Run DACI on features stored in the same NPZ format as ``train.py``."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dcr_cbm import DACI, DCRCBM, DCRConfig, DGCRConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--concept_names", type=Path, help="Optional JSON list in concept order")
    parser.add_argument("--output", type=Path, default=Path("outputs/daci.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = DCRCBM(DCRConfig(**checkpoint["config"])).to(device)
    if checkpoint["dgcr_config"] is not None:
        model.attach_dgcr(DGCRConfig(**checkpoint["dgcr_config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True); model.eval()
    raw = np.load(args.data)
    train_x = torch.as_tensor(raw["train_features"], dtype=torch.float32, device=device)
    test_x = torch.as_tensor(raw["test_features"], dtype=torch.float32, device=device)
    with torch.no_grad():
        train_out, test_out = model(train_x), model(test_x)
    daci = DACI().fit(train_out["z_refined"])
    result = daci.explain(test_out["z_refined"], test_out["uncertainty"], model.normalized_classifier)
    names = json.loads(args.concept_names.read_text()) if args.concept_names else [f"concept_{i}" for i in range(model.config.num_concepts)]
    rows = []
    for sample in range(len(test_x)):
        order = result["presence_support"][sample].argsort(descending=True)
        rows.append({"sample": sample, "prediction": int(result["prediction"][sample]),
                     "concepts": [{"name": names[int(i)],
                                   "presence_support": float(result["presence_support"][sample, i]),
                                   "absence_support": float(result["absence_support"][sample, i])}
                                  for i in order]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
