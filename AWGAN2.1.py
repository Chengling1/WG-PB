import argparse
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM



DEFAULT_GRAPH_DIR = r"D:\Pysoftware\vsproject\GAN1\data\graph\seq543_esm2_knn3_cosine0.7"
DEFAULT_LABEL_FILE = r"D:\Pysoftware\vsproject\GAN1\Raw_data\PDNA-543-train.txt"
DEFAULT_OUTPUT_DIR = r"D:\Pysoftware\vsproject\GAN1\data\graph_aug\seq543_esm2_awgan2.7_knn3_ratio1_1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AWGAN minority-node augmentation for residue graph .npz files.")
    parser.add_argument("--graph-dir", default=DEFAULT_GRAPH_DIR, help="Input graph .npz directory.")
    parser.add_argument("--label-file", default=DEFAULT_LABEL_FILE, help="Three-line protein label file.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output augmented graph directory.")
    parser.add_argument("--minority-label", type=int, default=1, help="Minority class label.")
    parser.add_argument("--majority-label", type=int, default=0, help="Majority class label.")
    parser.add_argument(
        "--target-majority-per-minority",
        type=int,
        default=1,
        help="Target majority nodes per minority node after augmentation; 1 means minority:majority=1:1.",
    )
    parser.add_argument("--k", type=int, default=3, help="KNN k for new-to-old edges.")
    parser.add_argument("--latent-dim", type=int, default=16, help="Generator latent dimension.")
    parser.add_argument("--gan-epochs", type=int, default=100, help="AWGAN training epochs.")
    parser.add_argument("--classifier-epochs", type=int, default=50, help="Self-trained minority-probability predictor epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training and generation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_three_line_labels(label_file: str) -> Dict[str, Tuple[str, np.ndarray]]:
    with open(label_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) % 3 != 0:
        raise ValueError(f"Label file line count {len(lines)} is not divisible by 3.")

    label_map = {}
    for i in range(0, len(lines), 3):
        protein_id = lines[i].lstrip(">")
        seq = lines[i + 1].upper()
        labels = np.array([int(v) for v in lines[i + 2]], dtype=np.int64)
        if len(seq) != labels.shape[0]:
            raise ValueError(f"Sequence/label length mismatch for {protein_id}: {len(seq)} vs {labels.shape[0]}")
        label_map[protein_id] = (seq, labels)

    return label_map


def np_scalar_to_str(value) -> str:
    arr = np.asarray(value)
    return str(arr.item() if arr.shape == () else arr)


def graph_id(data: np.lib.npyio.NpzFile) -> str:
    return f"{np_scalar_to_str(data['pdb_id'])}_{np_scalar_to_str(data['chain'])}"


def load_graphs(graph_dir: str, label_map: Dict[str, Tuple[str, np.ndarray]]) -> List[Dict[str, object]]:
    graph_paths = sorted(Path(graph_dir).glob("*.npz"))
    if not graph_paths:
        raise FileNotFoundError(f"No graph .npz files found in: {graph_dir}")

    graphs = []
    for path in graph_paths:
        data = np.load(path, allow_pickle=True)
        pdb_id = np_scalar_to_str(data["pdb_id"])
        chain = np_scalar_to_str(data["chain"])
        pid = f"{pdb_id}_{chain}"
        if pid in label_map:
            label_key = pid
        elif pdb_id in label_map:
            label_key = pdb_id
        else:
            examples = ", ".join(list(label_map.keys())[:5])
            raise KeyError(
                f"No labels found for graph id {pid} or pdb id {pdb_id} from file {path.name}. "
                f"Example label ids: {examples}"
            )

        seq, y = label_map[label_key]
        x = data["x"].astype(np.float32, copy=False)
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Graph/label node count mismatch for {pid} using label id {label_key}: "
                f"{x.shape[0]} vs {y.shape[0]}"
            )

        edge_index = data["edge_index"].astype(np.int64, copy=False)
        edge_weight = data["edge_weight"].astype(np.float32, copy=False)

        graphs.append(
            {
                "path": path,
                "pdb_id": pdb_id,
                "chain": chain,
                "protein_id": pid,
                "label_id": label_key,
                "seq": seq,
                "x": x,
                "y": y,
                "edge_index": edge_index,
                "edge_weight": edge_weight,
            }
        )

    return graphs


class MultiScaleCNNPredictor(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 128,
        kernels: Tuple[int, ...] = (3, 5, 7),
        attn_heads: int = 4,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(feat_dim)
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        self.input_drop = nn.Dropout(0.1)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=hidden_dim,
                        out_channels=hidden_dim,
                        kernel_size=kernel,
                        padding=kernel // 2,
                    ),
                    nn.BatchNorm1d(hidden_dim),
                    nn.GELU(),
                )
                for kernel in kernels
            ]
        )
        self.scale_score = nn.Linear(hidden_dim, 1)
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=attn_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward_sequence(self, x_seq: torch.Tensor) -> torch.Tensor:
        h = self.input_drop(F.gelu(self.input_proj(self.input_norm(x_seq))))
        conv_in = h.transpose(0, 1).unsqueeze(0)
        contexts = [branch(conv_in).squeeze(0).transpose(0, 1) for branch in self.branches]
        context_stack = torch.stack(contexts, dim=1)
        scale_weight = torch.softmax(self.scale_score(context_stack).squeeze(-1), dim=1)
        context = torch.sum(context_stack * scale_weight.unsqueeze(-1), dim=1)
        context = self.context_norm(context)

        attn_out, _ = self.self_attn(
            context.unsqueeze(0),
            context.unsqueeze(0),
            context.unsqueeze(0),
            need_weights=False,
        )
        attn_out = attn_out.squeeze(0)
        gate = self.fusion_gate(torch.cat([h, context, attn_out], dim=-1))
        fused = self.fusion_norm(h + gate * attn_out + (1.0 - gate) * context)
        return self.classifier(fused).view(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"Expected x with shape (N, F), got {tuple(x.shape)}")
        return self.forward_sequence(x)


class AutoBalancedFocalLoss(nn.Module):
    def __init__(self, alpha_pos: float, alpha_neg: float, gamma: float = 2.0):
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(targets == 1.0, prob, 1.0 - prob)
        alpha_t = torch.where(
            targets == 1.0,
            torch.full_like(targets, self.alpha_pos),
            torch.full_like(targets, self.alpha_neg),
        )
        focal = (1.0 - pt).clamp_min(1e-6).pow(self.gamma)
        return (alpha_t * focal * bce).mean()


def build_stratified_node_split(graphs: List[Dict[str, object]], val_ratio: float = 0.2, seed: int = 42):
    labels = np.concatenate([graph["y"] for graph in graphs]).astype(np.int64)
    global_idx = np.arange(labels.shape[0])

    if len(np.unique(labels)) == 2 and np.bincount(labels).min() >= 2:
        train_idx, val_idx = train_test_split(
            global_idx,
            test_size=val_ratio,
            random_state=seed,
            shuffle=True,
            stratify=labels,
        )
    else:
        train_idx, val_idx = train_test_split(
            global_idx,
            test_size=val_ratio,
            random_state=seed,
            shuffle=True,
        )

    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    split = []
    offset = 0

    for graph in graphs:
        num_nodes = len(graph["y"])
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        for local_idx in range(num_nodes):
            global_id = offset + local_idx
            if global_id in train_set:
                train_mask[local_idx] = True
            elif global_id in val_set:
                val_mask[local_idx] = True
        split.append((train_mask, val_mask))
        offset += num_nodes

    return split


@torch.no_grad()
def evaluate_predictor(model: MultiScaleCNNPredictor, graphs: List[Dict[str, object]], split, device: torch.device):
    model.eval()
    probs = []
    labels = []

    for graph, (_, val_mask_cpu) in zip(graphs, split):
        if not val_mask_cpu.any():
            continue
        x_seq = torch.tensor(graph["x"], dtype=torch.float32, device=device)
        y_seq = torch.tensor(graph["y"], dtype=torch.long, device=device)
        val_mask = val_mask_cpu.to(device)
        logits = model.forward_sequence(x_seq)
        probs.append(torch.sigmoid(logits[val_mask]).detach().cpu())
        labels.append(y_seq[val_mask].detach().cpu())

    if not probs:
        return float("nan"), float("nan")

    probs_np = torch.cat(probs).numpy()
    labels_np = torch.cat(labels).numpy()
    auc = roc_auc_score(labels_np, probs_np) if len(np.unique(labels_np)) == 2 else float("nan")

    best_mcc = -1.0
    for threshold in np.linspace(0.01, 0.99, 99):
        pred = (probs_np >= threshold).astype(int)
        # Older scikit-learn versions warn and return NaN for constant predictions.
        mcc = 0.0 if len(np.unique(pred)) < 2 else matthews_corrcoef(labels_np, pred)
        best_mcc = max(best_mcc, mcc)
    return auc, best_mcc


class Generator(nn.Module):
    def __init__(self, latent_dim: int, feat_dim: int):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Linear(latent_dim, 128), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Linear(128, 256), nn.ReLU())
        self.bottleneck = nn.Sequential(nn.Linear(256, 512), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Linear(512 + 256, 256), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Linear(256 + 128, 128), nn.ReLU())
        self.out = nn.Linear(128 + latent_dim, feat_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(z)
        e2 = self.enc2(e1)
        h = self.bottleneck(e2)
        d2 = self.dec2(torch.cat([h, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return self.out(torch.cat([d1, z], dim=1))


class Discriminator(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Linear(feat_dim, 256), nn.LeakyReLU(0.2))
        self.enc2 = nn.Sequential(nn.Linear(256, 128), nn.LeakyReLU(0.2))
        self.bottleneck = nn.Sequential(nn.Linear(128, 64), nn.LeakyReLU(0.2))
        self.dec2 = nn.Sequential(nn.Linear(64 + 128, 128), nn.LeakyReLU(0.2))
        self.dec1 = nn.Sequential(nn.Linear(128 + 256, 256), nn.LeakyReLU(0.2))
        self.out = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        h = self.bottleneck(e2)
        d2 = self.dec2(torch.cat([h, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return self.out(d1)


def train_classifier(
    graphs: List[Dict[str, object]],
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> MultiScaleCNNPredictor:
    feat_dim = graphs[0]["x"].shape[1]
    model = MultiScaleCNNPredictor(feat_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    split = build_stratified_node_split(graphs, val_ratio=0.2, seed=42)
    train_labels = []
    for graph, (train_mask, _) in zip(graphs, split):
        train_labels.append(torch.tensor(graph["y"], dtype=torch.long)[train_mask])
    train_labels = torch.cat(train_labels)
    counts = torch.bincount(train_labels.long(), minlength=2).float()
    total = counts.sum().clamp_min(1.0)
    alpha_neg = (counts[1] / total).item() if counts[1] > 0 else 0.5
    alpha_pos = (counts[0] / total).item() if counts[0] > 0 else 0.5
    loss_fn = AutoBalancedFocalLoss(alpha_pos=alpha_pos, alpha_neg=alpha_neg, gamma=2.0)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="max",
        factor=0.5,
        patience=5,
    )

    print("\n========== Train attention multi-scale CNN predictor ==========")
    print(
        f"Stratified train counts={counts.tolist()}, "
        f"alpha_pos={alpha_pos:.4f}, alpha_neg={alpha_neg:.4f}, gamma=2.0"
    )

    hard_negative_ratio = 3
    warmup_epochs = 5
    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    patience = 15
    stale_epochs = 0

    for epoch in range(epochs):
        total_loss = 0.0
        total_nodes = 0
        graph_order = torch.randperm(len(graphs)).cpu().tolist()

        model.train()
        for graph_idx in graph_order:
            graph = graphs[graph_idx]
            train_mask_cpu, _ = split[graph_idx]
            if not train_mask_cpu.any():
                continue

            x_seq = torch.tensor(graph["x"], dtype=torch.float32, device=device)
            y_seq = torch.tensor(graph["y"], dtype=torch.float32, device=device)
            train_mask = train_mask_cpu.to(device)

            logits = model.forward_sequence(x_seq)
            candidate_idx = train_mask.nonzero(as_tuple=False).view(-1)

            if epoch >= warmup_epochs:
                pos_idx = candidate_idx[y_seq[candidate_idx] == 1.0]
                neg_idx = candidate_idx[y_seq[candidate_idx] == 0.0]
                if pos_idx.numel() > 0 and neg_idx.numel() > 0:
                    neg_probs = torch.sigmoid(logits[neg_idx].detach())
                    keep_neg = min(neg_idx.numel(), max(pos_idx.numel() * hard_negative_ratio, batch_size))
                    hard_order = torch.topk(neg_probs, k=keep_neg, largest=True).indices
                    candidate_idx = torch.cat([pos_idx, neg_idx[hard_order]], dim=0)

            loss = loss_fn(logits[candidate_idx], y_seq[candidate_idx])

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite predictor loss at epoch {epoch}, graph {graph['protein_id']}."
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            total_loss += loss.item() * candidate_idx.numel()
            total_nodes += candidate_idx.numel()

        if epoch % 5 == 0 or epoch == epochs - 1:
            val_auc, val_mcc = evaluate_predictor(model, graphs, split, device)
            score_auc = 0.0 if math.isnan(val_auc) else val_auc
            score_mcc = 0.0 if math.isnan(val_mcc) else val_mcc
            score = score_auc + score_mcc
            scheduler.step(score)

            if score > best_score + 1e-4:
                best_score = score
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 5

            print(
                f"attn-msCNN epoch {epoch:03d} | "
                f"focal_loss={total_loss / max(total_nodes, 1):.4f} | "
                f"val_auc={val_auc:.4f} | val_mcc={val_mcc:.4f}"
            )

            if stale_epochs >= patience and epoch + 1 < epochs:
                print(f"Early stop predictor at epoch {epoch:03d}; best_epoch={best_epoch:03d}.")
                break

    if best_state is not None:
        model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
        print(f"Loaded best predictor weights from epoch {best_epoch:03d}.")

    model.eval()
    return model


def noise_filtering(x_all: torch.Tensor, y_all: torch.Tensor, minority_label: int = 1) -> torch.Tensor:
    x_min = x_all[y_all == minority_label]
    if x_min.size(0) < 3:
        print(f"Minority samples are too few ({x_min.size(0)}); skip noise filtering.")
        return x_min.detach()

    x_min_np = x_min.detach().cpu().numpy()
    k_lof = min(5, len(x_min_np) - 1)

    lof = LocalOutlierFactor(n_neighbors=k_lof, contamination="auto")
    lof_label = lof.fit_predict(x_min_np)

    svm = OneClassSVM(nu=0.1, kernel="rbf", gamma="scale")
    svm.fit(x_min_np)
    svm_label = svm.predict(x_min_np)

    noise_mask = (lof_label == -1) & (svm_label == -1)
    x_clean_np = x_min_np[~noise_mask]
    if len(x_clean_np) == 0:
        x_clean_np = x_min_np

    print("\n========== Minority noise filtering ==========")
    print(f"Before filtering: {len(x_min_np)}")
    print(f"After filtering:  {len(x_clean_np)}")

    return torch.tensor(x_clean_np, dtype=x_all.dtype, device=x_all.device)


def gradient_penalty(disc: Discriminator, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    eps = torch.rand(real.size(0), 1, device=real.device).expand_as(real)
    inter = eps * real + (1.0 - eps) * fake
    inter.requires_grad_(True)
    d_inter = disc(inter)
    grad = torch.autograd.grad(
        outputs=d_inter,
        inputs=inter,
        grad_outputs=torch.ones_like(d_inter),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def train_awgan(
    x_min_clean: torch.Tensor,
    latent_dim: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Generator:
    feat_dim = x_min_clean.size(1)
    gen = Generator(latent_dim, feat_dim).to(device)
    disc = Discriminator(feat_dim).to(device)
    opt_g = optim.Adam(gen.parameters(), lr=1e-4, betas=(0.5, 0.9))
    opt_d = optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.9))
    batch_size = min(batch_size, x_min_clean.size(0))

    print("\n========== Train AWGAN ==========")
    for epoch in range(epochs):
        for _ in range(5):
            idx = torch.randperm(x_min_clean.size(0), device=device)[:batch_size]
            real = x_min_clean[idx]
            z = torch.randn(real.size(0), latent_dim, device=device)
            fake = gen(z).detach()

            loss_d = disc(fake).mean() - disc(real).mean() + 10.0 * gradient_penalty(disc, real, fake)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

        z = torch.randn(batch_size, latent_dim, device=device)
        fake = gen(z)
        loss_g = -disc(fake).mean()
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"AWGAN epoch {epoch:03d} | D_loss={loss_d.item():.4f} | G_loss={loss_g.item():.4f}")

    gen.eval()
    return gen


def generation_plan(graphs: List[Dict[str, object]], minority_label: int, majority_label: int, majority_per_minority: int) -> Dict[str, int]:
    plan = {}
    total_gen = 0
    print("\n========== Generation plan ==========")
    for graph in graphs:
        y = graph["y"]
        num_min = int(np.sum(y == minority_label))
        num_maj = int(np.sum(y == majority_label))
        target_min = int(math.ceil(num_maj / majority_per_minority))
        num_gen = max(0, target_min - num_min)
        plan[graph["protein_id"]] = num_gen
        total_gen += num_gen
        print(f"{graph['protein_id']}: minority={num_min}, majority={num_maj}, generate={num_gen}")
    print(f"Total generated nodes: {total_gen}")
    return plan


def generate_nodes_batched(
    gen: Generator,
    num_gen: int,
    latent_dim: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    chunks = []
    with torch.no_grad():
        for start in range(0, num_gen, batch_size):
            cur = min(batch_size, num_gen - start)
            z = torch.randn(cur, latent_dim, device=device)
            chunks.append(gen(z).detach())
    return torch.cat(chunks, dim=0) if chunks else torch.empty((0, 0), device=device)


def build_new_edges(
    x_old: torch.Tensor,
    x_new: torch.Tensor,
    new_probs: torch.Tensor,
    original_num_nodes: int,
    k: int,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if x_new.size(0) == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty((0,), dtype=np.float32)

    k_eff = min(k, x_old.size(0))
    x_old_norm = F.normalize(x_old.float(), p=2, dim=1)
    x_new_norm = F.normalize(x_new.float(), p=2, dim=1)

    src_parts = []
    dst_parts = []
    weight_parts = []

    for start in range(0, x_new.size(0), batch_size):
        end = min(start + batch_size, x_new.size(0))
        sim = x_new_norm[start:end] @ x_old_norm.t()
        cosine_dist = 1.0 - sim
        euclidean_dist = torch.cdist(x_new[start:end].float(), x_old.float(), p=2)
        hybrid_dist = 0.7 * cosine_dist + 0.3 * euclidean_dist
        topk = torch.topk(hybrid_dist, k=k_eff, dim=1, largest=False, sorted=False).indices

        new_global = torch.arange(
            original_num_nodes + start,
            original_num_nodes + end,
            device=x_new.device,
            dtype=torch.long,
        ).view(-1, 1).repeat(1, k_eff)

        probs = new_probs[start:end].view(-1, 1).repeat(1, k_eff)
        src = new_global.reshape(-1)
        dst = topk.reshape(-1)
        weights = probs.reshape(-1)

        src_parts.extend([src, dst])
        dst_parts.extend([dst, src])
        weight_parts.extend([weights, weights])

    edge_index = torch.stack([torch.cat(src_parts), torch.cat(dst_parts)], dim=0)
    edge_weight = torch.cat(weight_parts)
    return edge_index.cpu().numpy().astype(np.int64), edge_weight.cpu().numpy().astype(np.float32)


def save_augmented_graph(
    graph: Dict[str, object],
    x_new: torch.Tensor,
    classifier: MultiScaleCNNPredictor,
    output_dir: Path,
    k: int,
    batch_size: int,
    minority_label: int,
    target_majority_per_minority: int,
) -> None:
    x_old_np = graph["x"]
    y_old_np = graph["y"]
    edge_index_old = graph["edge_index"]
    edge_weight_old = graph["edge_weight"]
    device = x_new.device

    x_old = torch.tensor(x_old_np, dtype=torch.float32, device=device)

    if x_new.size(0) > 0:
        with torch.no_grad():
            new_probs = torch.sigmoid(classifier(x_new)).clamp(0.0, 1.0)
        new_edge_index, new_edge_weight = build_new_edges(
            x_old=x_old,
            x_new=x_new,
            new_probs=new_probs,
            original_num_nodes=x_old.size(0),
            k=k,
            batch_size=batch_size,
        )
        x_aug = np.concatenate([x_old_np, x_new.cpu().numpy().astype(np.float32)], axis=0)
        y_new = np.full(x_new.size(0), minority_label, dtype=np.int64)
        y_aug = np.concatenate([y_old_np, y_new], axis=0)
        edge_index_aug = np.concatenate([edge_index_old, new_edge_index], axis=1)
        edge_weight_aug = np.concatenate([edge_weight_old.astype(np.float32), new_edge_weight], axis=0)
        new_probs_np = new_probs.cpu().numpy().astype(np.float32)
    else:
        x_aug = x_old_np
        y_aug = y_old_np
        edge_index_aug = edge_index_old
        edge_weight_aug = edge_weight_old.astype(np.float32)
        new_probs_np = np.empty((0,), dtype=np.float32)

    save_path = output_dir / graph["path"].name
    np.savez_compressed(
        save_path,
        pdb_id=graph["pdb_id"],
        chain=graph["chain"],
        seq=graph["seq"],
        x=x_aug.astype(np.float32, copy=False),
        seq_feat=x_aug.astype(np.float32, copy=False),
        y=y_aug.astype(np.int64, copy=False),
        edge_index=edge_index_aug.astype(np.int64, copy=False),
        edge_weight=edge_weight_aug.astype(np.float32, copy=False),
        generated_mask=np.concatenate(
            [np.zeros(len(y_old_np), dtype=bool), np.ones(x_new.size(0), dtype=bool)]
        ),
        new_node_minority_prob=new_probs_np,
        k=np.int64(k),
        metric="point7_cosine_distance_point3_euclidean_distance",
        target_ratio=f"minority:majority=1:{target_majority_per_minority}",
    )

    num_min = int(np.sum(y_aug == minority_label))
    num_maj = int(len(y_aug) - num_min)
    print(
        f"{save_path.name}: old_nodes={len(y_old_np)}, new_nodes={x_new.size(0)}, "
        f"aug_nodes={len(y_aug)}, minority={num_min}, majority={num_maj}, edges={edge_weight_aug.shape[0]}"
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    label_map = parse_three_line_labels(args.label_file)
    graphs = load_graphs(args.graph_dir, label_map)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_all_np = np.concatenate([g["x"] for g in graphs], axis=0).astype(np.float32)
    y_all_np = np.concatenate([g["y"] for g in graphs], axis=0).astype(np.int64)
    x_all = torch.tensor(x_all_np, dtype=torch.float32, device=device)
    y_all = torch.tensor(y_all_np, dtype=torch.long, device=device)

    print("\n========== Original dataset ==========")
    print(f"Graphs: {len(graphs)}")
    print(f"Nodes: {x_all.size(0)}")
    print(f"Class counts: {torch.bincount(y_all, minlength=2).detach().cpu().tolist()}")

    classifier = train_classifier(
        graphs=graphs,
        epochs=args.classifier_epochs,
        batch_size=args.batch_size,
        device=device,
    )

    x_min_clean = noise_filtering(x_all, y_all, minority_label=args.minority_label)
    if x_min_clean.numel() == 0:
        raise ValueError("No clean minority samples are available for AWGAN training.")

    gen = train_awgan(
        x_min_clean=x_min_clean,
        latent_dim=args.latent_dim,
        epochs=args.gan_epochs,
        batch_size=args.batch_size,
        device=device,
    )

    plan = generation_plan(
        graphs=graphs,
        minority_label=args.minority_label,
        majority_label=args.majority_label,
        majority_per_minority=args.target_majority_per_minority,
    )

    print("\n========== Save augmented graphs ==========")
    total_new = 0
    for graph in graphs:
        num_gen = plan[graph["protein_id"]]
        x_new = generate_nodes_batched(
            gen=gen,
            num_gen=num_gen,
            latent_dim=args.latent_dim,
            batch_size=args.batch_size,
            device=device,
        )
        if x_new.numel() == 0:
            x_new = torch.empty((0, x_all.size(1)), dtype=torch.float32, device=device)
        total_new += x_new.size(0)
        save_augmented_graph(
            graph=graph,
            x_new=x_new,
            classifier=classifier,
            output_dir=output_dir,
            k=args.k,
            batch_size=args.batch_size,
            minority_label=args.minority_label,
            target_majority_per_minority=args.target_majority_per_minority,
        )

    print(f"\nDone! Saved {len(graphs)} augmented graphs to: {output_dir}")
    print(f"Total generated nodes: {total_new}")


if __name__ == "__main__":
    main()
