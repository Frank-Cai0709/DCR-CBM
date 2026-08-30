"""Select training-only representative and inter-class boundary exemplars."""
from __future__ import annotations
import argparse
import csv
import shutil
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans


def unique_nearest(samples: np.ndarray, centers: np.ndarray) -> list[int]:
    chosen = []
    distance = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    for cluster in range(len(centers)):
        for index in np.argsort(distance[:, cluster]):
            if int(index) not in chosen:
                chosen.append(int(index)); break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Representative/boundary exemplar selection")
    parser.add_argument("--features", type=Path, required=True,
                        help="Training feature NPZ from extract_features.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representative", type=int, default=4)
    parser.add_argument("--boundary", type=int, default=4)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    raw = np.load(args.features, allow_pickle=False)
    embeddings = np.asarray(raw["embeddings"], dtype=np.float32)
    labels = np.asarray(raw["labels"], dtype=np.int64)
    paths = np.asarray(raw["paths"]).astype(str)
    class_names = np.asarray(raw["class_names"]).astype(str)
    if len(embeddings) != len(labels) or len(labels) != len(paths):
        raise ValueError("embeddings, labels, and paths must have equal lengths")
    if len(class_names) < 2:
        raise ValueError("boundary selection requires at least two classes")
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-8)
    centroids = np.stack([embeddings[labels == index].mean(0)
                          for index in range(len(class_names))])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True).clip(1e-8)
    manifest = []
    for class_index, class_name in enumerate(class_names):
        global_indices = np.flatnonzero(labels == class_index)
        if not len(global_indices):
            raise ValueError(f"class {class_name!r} has no samples")
        class_features = embeddings[global_indices]
        count = min(args.representative, len(global_indices))
        kmeans = KMeans(n_clusters=count, random_state=args.seed, n_init=10).fit(class_features)
        local = unique_nearest(class_features, kmeans.cluster_centers_)
        representative_indices = [int(global_indices[index]) for index in local]
        similarities = class_features @ centroids.T
        own = similarities[:, class_index]
        competitor = np.max(np.delete(similarities, class_index, axis=1), axis=1)
        boundary_indices = []
        for local_index in np.argsort(own - competitor):
            index = int(global_indices[local_index])
            if index not in representative_indices:
                boundary_indices.append(index)
            if len(boundary_indices) == args.boundary:
                break
        destination = args.output / class_name
        destination.mkdir(parents=True, exist_ok=True)
        for kind, selected in (("representative", representative_indices),
                               ("boundary", boundary_indices)):
            for rank, index in enumerate(selected, start=1):
                source = Path(paths[index])
                target = destination / f"{kind}_{rank:02d}_{source.name}"
                shutil.copy2(source, target)
                manifest.append({"class_index": class_index, "class_name": class_name,
                                 "selection": kind, "rank": rank,
                                 "source_path": str(source), "selected_path": str(target)})
        print(f"{class_name}: {len(representative_indices)} representative, "
              f"{len(boundary_indices)} boundary")
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader(); writer.writerows(manifest)


if __name__ == "__main__":
    main()
