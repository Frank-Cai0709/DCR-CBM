"""Export normalized features from a frozen BioMedCLIP image encoder."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

DEFAULT_MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


class ImageFolderWithPath(ImageFolder):
    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, self.samples[index][0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen BioMedCLIP image features")
    parser.add_argument("--input", type=Path, required=True,
                        help="ImageFolder root: input/class_name/image.png")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError("Install open_clip_torch before extracting features") from exc
    kwargs = {"cache_dir": str(args.cache_dir)} if args.cache_dir else {}
    model, preprocess = open_clip.create_model_from_pretrained(args.model, **kwargs)
    device = torch.device(args.device)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dataset = ImageFolderWithPath(args.input, transform=preprocess)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    features, labels, paths = [], [], []
    with torch.inference_mode():
        for images, target, batch_paths in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                embedding = model.encode_image(images)
            features.append(torch.nn.functional.normalize(embedding.float(), dim=1).cpu())
            labels.append(target.cpu()); paths.extend(batch_paths)
    feature_array = torch.cat(features).numpy().astype(np.float32)
    label_array = torch.cat(labels).numpy().astype(np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, embeddings=feature_array, labels=label_array,
                        paths=np.asarray(paths), class_names=np.asarray(dataset.classes),
                        model=np.asarray(args.model))
    metadata = {"input": str(args.input.resolve()), "model": args.model, "frozen": True,
                "normalized": True, "samples": len(dataset),
                "feature_dim": feature_array.shape[1], "class_to_idx": dataset.class_to_idx}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
