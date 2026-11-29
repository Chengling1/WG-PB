import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


DEFAULT_FEATURE_DIR = r"D:\Pysoftware\vsproject\GAN1\data\feature\seq129_prott5"
DEFAULT_OUTPUT_DIR = r"D:\Pysoftware\vsproject\GAN1\data\graph\seq129_prott5_knn3_cosine0.7"
DEFAULT_K = 3

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build residue KNN cosine graphs from sequence features.")
    parser.add_argument("--feature-dir", default=DEFAULT_FEATURE_DIR, help="Directory containing feature .npz files.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save graph .npz files.")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="K for KNN cosine graph.")
    return parser.parse_args()


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, eps)


def add_edge(edges: Dict[Tuple[int, int], float], src: int, dst: int, weight: float) -> None:
    if src == dst:
        return
    key = (int(src), int(dst))
    if key not in edges or weight > edges[key]:
        edges[key] = float(weight)


def add_undirected_edge(edges: Dict[Tuple[int, int], float], src: int, dst: int, weight: float) -> None:
    add_edge(edges, src, dst, weight)
    add_edge(edges, dst, src, weight)


def build_graph(seq_feat: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    num_nodes = seq_feat.shape[0]
    edges: Dict[Tuple[int, int], float] = {}

    # Original sequence-neighbor edges are disabled; only KNN cosine edges are used.
    # for i in range(num_nodes - 1):
    #     add_undirected_edge(edges, i, i + 1, 1.0)

    if num_nodes > 1 and k > 0:
        k_eff = min(k, num_nodes - 1)
        feat = seq_feat.astype(np.float32, copy=False)
        feat_norm = l2_normalize(feat)
        cos_sim = feat_norm @ feat_norm.T
        sq_norm = np.sum(feat * feat, axis=1, keepdims=True)
        sq_dist = np.maximum(sq_norm + sq_norm.T - 2.0 * (feat @ feat.T), 0.0)
        euclidean_dist = np.sqrt(sq_dist)
        cosine_dist = 1.0 - cos_sim
        hybrid_dist = 0.7 * cosine_dist + 0.3 * euclidean_dist
        np.fill_diagonal(hybrid_dist, np.inf)

        knn_idx = np.argpartition(hybrid_dist, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_idx = np.arange(num_nodes)[:, None]
        knn_score = hybrid_dist[row_idx, knn_idx]
        order = np.argsort(knn_score, axis=1)
        knn_idx = np.take_along_axis(knn_idx, order, axis=1)
        knn_score = np.take_along_axis(knn_score, order, axis=1)

        for src in range(num_nodes):
            for dst in knn_idx[src]:
                add_undirected_edge(edges, src, int(dst), 1.0)

    if not edges:
        return np.empty((2, 0), dtype=np.int64), np.empty((0,), dtype=np.float32)

    edge_items = sorted(edges.items())
    edge_index = np.array([[src, dst] for (src, dst), _ in edge_items], dtype=np.int64).T
    edge_weight = np.array([weight for _, weight in edge_items], dtype=np.float32)
    return edge_index, edge_weight


def save_graph(feature_path: Path, output_dir: Path, k: int) -> None:
    data = np.load(feature_path, allow_pickle=True)
    seq_feat = data["seq_feat"].astype(np.float32, copy=False)
    edge_index, edge_weight = build_graph(seq_feat, k)

    save_path = output_dir / feature_path.name
    np.savez_compressed(
        save_path,
        pdb_id=data["pdb_id"],
        chain=data["chain"],
        seq=data["seq"],
        x=seq_feat,
        seq_feat=seq_feat,
        edge_index=edge_index,
        edge_weight=edge_weight,
        k=np.int64(k),
        metric="point7_cosine_distance_point3_euclidean_distance",
    )

    print(
        f"{feature_path.name}: nodes={seq_feat.shape[0]}, "
        f"feat_dim={seq_feat.shape[1]}, edges={edge_weight.shape[0]}"
    )


def main() -> None:
    args = parse_args()
    feature_dir = Path(args.feature_dir)
    output_dir = Path(args.output_dir)

    if not feature_dir.exists():
        raise FileNotFoundError(f"Feature directory does not exist: {feature_dir}")
    if args.k < 0:
        raise ValueError("k must be >= 0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_files = sorted(feature_dir.glob("*.npz"))
    if not feature_files:
        raise FileNotFoundError(f"No .npz feature files found in: {feature_dir}")

    print(f"Feature dir: {feature_dir}")
    print(f"Output dir: {output_dir}")
    print(f"KNN k={args.k}, metric=point7_cosine_distance_point3_euclidean_distance")

    for feature_path in feature_files:
        save_graph(feature_path, output_dir, args.k)

    print(f"\nDone! Saved {len(feature_files)} graph files to: {output_dir}")


if __name__ == "__main__":
    main()
