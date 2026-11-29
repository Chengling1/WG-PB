import csv
import gc
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


TRAIN_GRAPH_DIR = r"D:\Pysoftware\vsproject\GAN1\data\graph_aug\seq573_awgan2.7_knn3_ratio1_1"
TEST_GRAPH_DIR = r"D:\Pysoftware\vsproject\GAN1\data\graph\seq129_knn3_cosine0.7"
TEST_LABEL_FILE = r"D:\Pysoftware\vsproject\GAN1\Raw_data\DNA-129_Test.txt"
OUTPUT_DIR = r"D:\Pysoftware\vsproject\GAN1\data\predict"
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "best_predict_copy_edge_attn_model.pt")
PREDICTION_CSV = os.path.join(OUTPUT_DIR, "seq129_predictions.csv")
RUN_LOG_CSV = os.path.join(OUTPUT_DIR, "predict_copy_seed_runs.csv")
RUN_SEEDS = (42, 43, 44)
DEFAULT_DEVICE = os.environ.get("PREDICT_DEVICE", "cpu").strip().lower()


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device():
    if DEFAULT_DEVICE in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            print("PREDICT_DEVICE=cuda was requested, but CUDA is not available. Falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    if DEFAULT_DEVICE == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEFAULT_DEVICE != "cpu":
        print(f"Unknown PREDICT_DEVICE={DEFAULT_DEVICE!r}. Falling back to CPU.")
    return torch.device("cpu")


def calculate_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def safe_auc(y_true, y_prob):
    return float("nan") if len(np.unique(y_true)) < 2 else roc_auc_score(y_true, y_prob)


def safe_ap(y_true, y_prob):
    return float("nan") if len(np.unique(y_true)) < 2 else average_precision_score(y_true, y_prob)


def find_best_threshold_by_mcc(y_true, y_prob):
    best_thr = 0.5
    best_mcc = -1.0
    for thr in np.linspace(0.01, 0.99, 99):
        pred = (y_prob >= thr).astype(int)
        mcc = safe_mcc(y_true, pred)
        if mcc > best_mcc:
            best_mcc = mcc
            best_thr = thr
    return best_thr, best_mcc


def safe_mcc(y_true, y_pred):
    if len(np.unique(y_true)) < 2 or len(np.unique(y_pred)) < 2:
        return 0.0
    return matthews_corrcoef(y_true, y_pred)


def evaluate_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUC": safe_auc(y_true, y_prob),
        "AP": safe_ap(y_true, y_prob),
        "MCC": safe_mcc(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": calculate_specificity(y_true, y_pred),
    }


def parse_three_line_labels(label_file: str) -> Dict[str, Tuple[str, np.ndarray]]:
    with open(label_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) % 3 != 0:
        raise ValueError(f"Label file line count {len(lines)} is not divisible by 3.")

    label_map = {}
    for i in range(0, len(lines), 3):
        protein_id = lines[i].lstrip(">")
        seq = lines[i + 1].upper()
        y = np.array([int(v) for v in lines[i + 2]], dtype=np.int64)
        if len(seq) != y.shape[0]:
            raise ValueError(f"Sequence/label length mismatch for {protein_id}.")
        label_map[protein_id] = (seq, y)
    return label_map


def np_scalar_to_str(value) -> str:
    arr = np.asarray(value)
    return str(arr.item() if arr.shape == () else arr)


def graph_id(data: np.lib.npyio.NpzFile) -> str:
    return f"{np_scalar_to_str(data['pdb_id'])}_{np_scalar_to_str(data['chain'])}"


def resolve_label_key(pid: str, pdb_id: str, label_map: Dict[str, Tuple[str, np.ndarray]]) -> str:
    if pid in label_map:
        return pid
    if pdb_id in label_map:
        return pdb_id
    examples = ", ".join(list(label_map.keys())[:5])
    raise KeyError(f"No labels found for graph id {pid} or pdb id {pdb_id}. Example label ids: {examples}")


def load_graph_dir(graph_dir: str, label_map: Dict[str, Tuple[str, np.ndarray]] = None):
    paths = sorted(Path(graph_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz graph files found in: {graph_dir}")

    xs = []
    ys = []
    edge_indices = []
    edge_weights = []
    generated_masks = []
    records = []
    graph_ids = []
    graph_slices = []
    offset = 0

    for path in paths:
        data = np.load(path, allow_pickle=True)
        x = data["x"].astype(np.float32, copy=False)
        pdb_id = np_scalar_to_str(data["pdb_id"])
        chain = np_scalar_to_str(data["chain"])
        pid = f"{pdb_id}_{chain}"

        if "y" in data.files:
            y = data["y"].astype(np.int64, copy=False)
            seq = np_scalar_to_str(data["seq"])
        else:
            if label_map is None:
                raise KeyError(f"{path.name} has no y, and no label map was provided.")
            label_key = resolve_label_key(pid, pdb_id, label_map)
            seq, y = label_map[label_key]

        if x.shape[0] != y.shape[0]:
            raise ValueError(f"{path.name}: x/y node count mismatch: {x.shape[0]} vs {y.shape[0]}")

        edge_index = data["edge_index"].astype(np.int64, copy=False) + offset
        if "edge_weight" in data.files:
            edge_weight = data["edge_weight"].astype(np.float32, copy=False)
        else:
            edge_weight = np.ones(edge_index.shape[1], dtype=np.float32)

        if edge_weight.shape[0] != edge_index.shape[1]:
            raise ValueError(
                f"{path.name}: edge_weight length does not match edge count: "
                f"{edge_weight.shape[0]} vs {edge_index.shape[1]}"
            )

        if "generated_mask" in data.files:
            generated_mask = data["generated_mask"].astype(bool, copy=False)
        else:
            generated_mask = np.zeros(x.shape[0], dtype=bool)
        if generated_mask.shape[0] != x.shape[0]:
            raise ValueError(f"{path.name}: generated_mask length does not match node count.")

        xs.append(x)
        ys.append(y)
        edge_indices.append(edge_index)
        edge_weights.append(edge_weight)
        generated_masks.append(generated_mask)
        graph_ids.append(pid)
        graph_slices.append((offset, offset + x.shape[0]))

        for local_idx in range(x.shape[0]):
            records.append(
                {
                    "protein_id": pid,
                    "residue_index": local_idx + 1,
                    "residue": seq[local_idx] if local_idx < len(seq) else "",
                }
            )

        offset += x.shape[0]

    graph = SimpleNamespace()
    graph.x = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32)
    graph.y = torch.tensor(np.concatenate(ys, axis=0), dtype=torch.long)
    graph.edge_index = torch.tensor(np.concatenate(edge_indices, axis=1), dtype=torch.long)
    graph.edge_weight = torch.tensor(np.concatenate(edge_weights, axis=0), dtype=torch.float32)
    graph.generated_mask = torch.tensor(np.concatenate(generated_masks, axis=0), dtype=torch.bool)
    graph.num_nodes = graph.x.size(0)
    graph.records = records
    graph.paths = paths
    graph.graph_ids = graph_ids
    graph.graph_slices = graph_slices
    return graph


def create_train_val_split(data, train_ratio=0.8, seed=42):
    graph_idx = np.arange(len(data.graph_slices))
    graph_pos_ratio = np.array(
        [
            float((data.y[start:end] == 1).float().mean().item())
            for start, end in data.graph_slices
        ],
        dtype=np.float32,
    )
    if len(graph_idx) >= 10 and np.unique(graph_pos_ratio).size >= 4:
        bins = np.quantile(graph_pos_ratio, [0.25, 0.5, 0.75])
        stratify = np.digitize(graph_pos_ratio, bins, right=True)
    else:
        graph_has_positive = (graph_pos_ratio > 0).astype(np.int64)
        stratify = graph_has_positive if len(np.unique(graph_has_positive)) == 2 else None

    train_graph_idx, val_graph_idx = train_test_split(
        graph_idx,
        train_size=train_ratio,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    for idx in train_graph_idx:
        start, end = data.graph_slices[int(idx)]
        data.train_mask[start:end] = True
    for idx in val_graph_idx:
        start, end = data.graph_slices[int(idx)]
        data.val_mask[start:end] = True
    data.val_eval_mask = data.val_mask & (~data.generated_mask)
    data.train_graph_ids = [data.graph_ids[int(idx)] for idx in train_graph_idx]
    data.val_graph_ids = [data.graph_ids[int(idx)] for idx in val_graph_idx]
    return data


def normalize_by_train_split(train_data, test_data):
    train_x = train_data.x[train_data.train_mask]
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-6)
    train_data.x = (train_data.x - mean) / std
    test_data.x = (test_data.x - mean) / std
    return train_data, test_data


def print_data_info(name, data):
    print(f"\n========== {name} ==========")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.edge_index.size(1)}")
    print(f"Edge weight range: [{data.edge_weight.min().item():.6f}, {data.edge_weight.max().item():.6f}]")
    print(f"Feature dim: {data.x.size(1)}")
    print(f"Label counts: {torch.bincount(data.y, minlength=2).tolist()}")
    if hasattr(data, "train_mask"):
        print(f"Train nodes: {int(data.train_mask.sum())}")
        print(f"Train label counts: {torch.bincount(data.y[data.train_mask], minlength=2).tolist()}")
    if hasattr(data, "val_mask"):
        print(f"Val nodes: {int(data.val_mask.sum())}")
        print(f"Val label counts: {torch.bincount(data.y[data.val_mask], minlength=2).tolist()}")


class WeightedSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)
        self.src_gate = nn.Linear(in_dim, 1)
        self.dst_gate = nn.Linear(in_dim, 1)
        self.weight_gate = nn.Linear(1, 1)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x, edge_index, edge_weight):
        src, dst = edge_index
        base_weight = edge_weight.view(-1, 1).to(x.dtype)
        gate = torch.sigmoid(self.src_gate(x[src]) + self.dst_gate(x[dst]) + self.weight_gate(base_weight))
        weight = base_weight * gate

        agg = torch.zeros_like(x)
        deg = torch.zeros(x.size(0), 1, dtype=x.dtype, device=x.device)

        agg.index_add_(0, dst, x[src] * weight)
        deg.index_add_(0, dst, weight)
        agg = agg / deg.clamp_min(1e-12)

        out = self.self_lin(x) + self.neigh_lin(agg)
        return self.dropout(F.gelu(self.norm(out)))


class RBPGraphNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=3):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.layers = nn.ModuleList([
            WeightedSAGELayer(hidden_dim, hidden_dim)
            for i in range(num_layers)
        ])
        self.layer_attn = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data):
        x = self.input_proj(self.input_norm(data.x))
        states = [x]
        for layer in self.layers:
            # Use saved edge weights during message passing. Generated-node edges carry
            # classifier probabilities, while ordinary KNN edges usually have weight 1.
            x = x + layer(x, data.edge_index, data.edge_weight)
            states.append(x)
        stack = torch.stack(states, dim=1)
        layer_weight = torch.softmax(self.layer_attn(stack).squeeze(-1), dim=1)
        x = torch.sum(stack * layer_weight.unsqueeze(-1), dim=1)
        return self.classifier(x).squeeze(-1)


class AutoBalancedFocalLoss(nn.Module):
    def __init__(self, alpha_pos, alpha_neg, gamma=2.0):
        super().__init__()
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
        self.gamma = float(gamma)

    def forward(self, logits, targets, sample_weight=None):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(targets == 1.0, prob, 1.0 - prob)
        alpha = torch.where(
            targets == 1.0,
            torch.full_like(targets, self.alpha_pos),
            torch.full_like(targets, self.alpha_neg),
        )
        focal = (1.0 - pt).clamp_min(1e-6).pow(self.gamma)
        loss = alpha * focal * bce
        if sample_weight is not None:
            loss = loss * sample_weight.to(loss.dtype)
            return loss.sum() / sample_weight.sum().clamp_min(1.0)
        return loss.mean()


def move_graph(data, device):
    moved = SimpleNamespace()
    moved.x = data.x.to(device)
    moved.y = data.y.to(device)
    moved.edge_index = data.edge_index.to(device)
    moved.edge_weight = data.edge_weight.to(device)
    moved.generated_mask = data.generated_mask.to(device)
    moved.num_nodes = data.num_nodes
    if hasattr(data, "train_mask"):
        moved.train_mask = data.train_mask.to(device)
    if hasattr(data, "val_mask"):
        moved.val_mask = data.val_mask.to(device)
    if hasattr(data, "val_eval_mask"):
        moved.val_eval_mask = data.val_eval_mask.to(device)
    return moved


def release_device_cache(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_one_epoch(model, data, optimizer, criterion, epoch, batch_size=4096, hard_negative_ratio=3, warmup_epochs=8):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(data)
    train_idx = data.train_mask.nonzero(as_tuple=False).view(-1)

    if epoch >= warmup_epochs:
        y_train = data.y[train_idx]
        pos_idx = train_idx[y_train == 1]
        neg_idx = train_idx[y_train == 0]
        if pos_idx.numel() > 0 and neg_idx.numel() > 0:
            neg_probs = torch.sigmoid(logits[neg_idx].detach())
            keep_neg = min(neg_idx.numel(), max(pos_idx.numel() * hard_negative_ratio, batch_size))
            hard_order = torch.topk(neg_probs, k=keep_neg, largest=True).indices
            train_idx = torch.cat([pos_idx, neg_idx[hard_order]], dim=0)

    sample_weight = torch.ones(train_idx.numel(), dtype=logits.dtype, device=logits.device)
    sample_weight[data.generated_mask[train_idx]] = 0.5
    loss = criterion(logits[train_idx], data.y[train_idx].float(), sample_weight=sample_weight)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    loss_value = loss.item()
    used_nodes = int(train_idx.numel())
    del loss, logits, train_idx, sample_weight
    return loss_value, used_nodes


@torch.no_grad()
def eval_data(model, data, mask_key=None):
    model.eval()
    logits = model(data)
    labels = data.y
    if mask_key is not None:
        mask = getattr(data, mask_key).bool()
        logits = logits[mask]
        labels = labels[mask]
    probs = torch.sigmoid(logits)
    return probs.detach().cpu().numpy(), labels.detach().cpu().numpy()


def build_focal_loss(data):
    original_train_mask = data.train_mask & (~data.generated_mask)
    y_train = data.y[original_train_mask]
    num_pos = int((y_train == 1).sum())
    num_neg = int((y_train == 0).sum())
    if num_pos == 0:
        raise ValueError("Original training split has no positive samples.")
    total = max(num_pos + num_neg, 1)
    alpha_pos = num_neg / total
    alpha_neg = num_pos / total
    print(
        f"\nOriginal train num_neg={num_neg}, num_pos={num_pos}, "
        f"focal_alpha_pos={alpha_pos:.4f}, focal_alpha_neg={alpha_neg:.4f}, gamma=2.0"
    )
    print("Generated training nodes use sample_weight=0.5 to reduce augmentation distribution shift.")
    return AutoBalancedFocalLoss(alpha_pos=alpha_pos, alpha_neg=alpha_neg, gamma=2.0)


def save_predictions(records: List[Dict[str, object]], labels, probs, threshold, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    preds = (probs >= threshold).astype(int)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["protein_id", "residue_index", "residue", "label", "probability", "prediction"],
        )
        writer.writeheader()
        for record, label, prob, pred in zip(records, labels, probs, preds):
            writer.writerow(
                {
                    "protein_id": record["protein_id"],
                    "residue_index": record["residue_index"],
                    "residue": record["residue"],
                    "label": int(label),
                    "probability": float(prob),
                    "prediction": int(pred),
                }
            )


if __name__ == "__main__":
    set_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    label_map = parse_three_line_labels(TEST_LABEL_FILE)
    train_data = load_graph_dir(TRAIN_GRAPH_DIR)
    test_data = load_graph_dir(TEST_GRAPH_DIR, label_map=label_map)
    train_data = create_train_val_split(train_data, train_ratio=0.8, seed=42)
    train_data, test_data = normalize_by_train_split(train_data, test_data)

    print_data_info("Train/Val enhanced 573", train_data)
    print(f"Train proteins: {len(train_data.train_graph_ids)}")
    print(f"Val proteins:   {len(train_data.val_graph_ids)}")
    print(f"Val original nodes: {int(train_data.val_eval_mask.sum())}")
    print(f"Val original label counts: {torch.bincount(train_data.y[train_data.val_eval_mask], minlength=2).tolist()}")
    print_data_info("Independent test 181", test_data)

    if train_data.x.size(1) != test_data.x.size(1):
        raise ValueError(f"Feature dim mismatch: train={train_data.x.size(1)}, test={test_data.x.size(1)}")

    device = choose_device()
    print(f"\nUsing device: {device}")
    if device.type == "cpu":
        print("CUDA is disabled by default for this large full-graph run. Set PREDICT_DEVICE=cuda to use GPU explicitly.")

    criterion = build_focal_loss(train_data).to(device)
    train_data_dev = move_graph(train_data, device)

    global_best_val_mcc = -1.0
    global_best_threshold = 0.5
    global_best_seed = None
    run_rows = []
    patience = 20
    max_epochs = 120

    print("\n========== Start deterministic multi-seed training ==========")
    for run_seed in RUN_SEEDS:
        set_seed(run_seed)
        model = RBPGraphNet(input_dim=train_data.x.size(1), hidden_dim=128, num_layers=3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
        )

        best_val_mcc = -1.0
        best_threshold = 0.5
        best_epoch = 0
        counter = 0
        seed_model_path = os.path.join(OUTPUT_DIR, f"best_predict_copy_edge_attn_seed{run_seed}.pt")

        print(f"\n----- Seed {run_seed} -----")
        for epoch in range(1, max_epochs + 1):
            loss, used_nodes = train_one_epoch(model, train_data_dev, optimizer, criterion, epoch=epoch)
            val_probs, val_labels = eval_data(model, train_data_dev, mask_key="val_eval_mask")
            val_threshold, val_mcc = find_best_threshold_by_mcc(val_labels, val_probs)
            val_metrics = evaluate_metrics(val_labels, val_probs, threshold=val_threshold)
            scheduler.step(val_mcc)

            print(
                f"Seed {run_seed} | Epoch {epoch:03d} | Loss {loss:.4f} | Used {used_nodes} | "
                f"Val AUC {val_metrics['AUC']:.4f} | Val AP {val_metrics['AP']:.4f} | "
                f"Val MCC {val_metrics['MCC']:.4f} | Thr {val_threshold:.2f}"
            )

            if val_mcc > best_val_mcc:
                best_val_mcc = val_mcc
                best_threshold = val_threshold
                best_epoch = epoch
                counter = 0
                torch.save(model.state_dict(), seed_model_path)
                if val_mcc > global_best_val_mcc:
                    global_best_val_mcc = val_mcc
                    global_best_threshold = val_threshold
                    global_best_seed = run_seed
                    torch.save(model.state_dict(), BEST_MODEL_PATH)
            else:
                counter += 1
                if counter >= patience:
                    print(f"Early stopping seed {run_seed}.")
                    break

        run_rows.append(
            {
                "seed": run_seed,
                "best_epoch": best_epoch,
                "best_val_mcc": best_val_mcc,
                "best_threshold": best_threshold,
                "model_path": seed_model_path,
            }
        )
        print(
            f"Seed {run_seed} best | epoch={best_epoch} | "
            f"val_mcc={best_val_mcc:.4f} | threshold={best_threshold:.2f}"
        )
        del model, optimizer, scheduler
        release_device_cache(device)

    with open(RUN_LOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["seed", "best_epoch", "best_val_mcc", "best_threshold", "model_path"],
        )
        writer.writeheader()
        writer.writerows(run_rows)

    print(f"\nBest validation MCC: {global_best_val_mcc:.4f}")
    print(f"Best threshold from validation: {global_best_threshold:.2f}")
    print(f"Best seed from validation: {global_best_seed}")
    print(f"Seed run log: {RUN_LOG_CSV}")

    print("\n========== Evaluate on independent 181 test set ==========")
    del train_data_dev, criterion
    release_device_cache(device)
    test_data_dev = move_graph(test_data, device)
    model = RBPGraphNet(input_dim=train_data.x.size(1), hidden_dim=128, num_layers=3).to(device)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    test_probs, test_labels = eval_data(model, test_data_dev, mask_key=None)
    test_metrics = evaluate_metrics(test_labels, test_probs, threshold=global_best_threshold)
    save_predictions(test_data.records, test_labels, test_probs, global_best_threshold, PREDICTION_CSV)

    print("\n" + "=" * 60)
    print("Final 181 Test Metrics")
    print("=" * 60)
    print(f"AUC:         {test_metrics['AUC']:.4f}")
    print(f"AP:          {test_metrics['AP']:.4f}")
    print(f"MCC:         {test_metrics['MCC']:.4f}")
    print(f"F1:          {test_metrics['F1']:.4f}")
    print(f"Precision:   {test_metrics['Precision']:.4f}")
    print(f"Recall:      {test_metrics['Recall']:.4f}")
    print(f"Specificity: {test_metrics['Specificity']:.4f}")
    print(f"Threshold:   {global_best_threshold:.2f}")
    print(f"Best seed:   {global_best_seed}")
    print(f"Predictions: {PREDICTION_CSV}")
