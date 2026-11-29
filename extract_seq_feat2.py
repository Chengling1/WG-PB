import gc
import os
from typing import Dict, List, Tuple
import numpy as np
import torch

CONFIG = {
    "input_file": r"D:\Pysoftware\vsproject\GAN1\Raw_data\RNA-495_Train.txt",
    "output_dir": r"D:\Pysoftware\vsproject\GAN1\data\feature\seq495_concat_esm2_prott5",
    "esm2_model_name": "esm2_t36_3B_UR50D",
    "esm2_layer": 36,
    "esm2_window": 1022,
    "esm2_overlap": 200,
    "prott5_model_name": "Rostlab/prot_t5_xl_uniref50",
    "prott5_window": 1000,
    "prott5_overlap": 200,
    "min_window_len": 10,
}


def clear_memory() -> None:
    torch.cuda.empty_cache()
    gc.collect()


def require_cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required, but torch.cuda.is_available() is False.")
    return torch.device("cuda")


def parse_four_line_format(file_path: str) -> List[Tuple[str, str]]:
    """
    Parse records like:
        >3b0v_D
        MKTVRQ...
        00111...
        00111...

    Return:
        [(protein_id, seq), ...]
    """
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) % 4 != 0:
        raise ValueError(f"Input line count {len(lines)} is not divisible by 4.")

    data = []
    for i in range(0, len(lines), 4):
        protein_id = lines[i].lstrip(">")
        seq = lines[i + 1].upper()
        data.append((protein_id, seq))

    return data


def clean_protein_sequence(seq: str) -> str:
    seq = seq.upper()
    for aa in ["U", "Z", "O", "B"]:
        seq = seq.replace(aa, "X")
    return seq


def build_windows(seq: str, window_size: int, overlap: int, min_len: int) -> Tuple[List[str], List[int]]:
    step = window_size - overlap
    windows = []
    starts = []

    for start in range(0, len(seq), step):
        end = min(start + window_size, len(seq))
        if end - start < min_len:
            continue
        windows.append(seq[start:end])
        starts.append(start)

    return windows, starts


def fuse_window_embeddings(
        all_embs: List[np.ndarray],
        starts: List[int],
        seq_len: int,
        overlap: int,
) -> np.ndarray:
    dim = all_embs[0].shape[1]
    total_emb = np.zeros((seq_len, dim), dtype=np.float32)
    weight_sum = np.zeros(seq_len, dtype=np.float32)

    for start, emb in zip(starts, all_embs):
        window_len = emb.shape[0]
        end = start + window_len

        weights = np.ones(window_len, dtype=np.float32)
        ramp = min(overlap // 2, window_len // 2)

        if ramp > 0:
            weights[:ramp] = np.linspace(0.1, 1.0, ramp)
            weights[-ramp:] = np.linspace(1.0, 0.1, ramp)

        total_emb[start:end] += emb * weights[:, None]
        weight_sum[start:end] += weights

    weight_sum[weight_sum == 0] = 1.0
    return (total_emb / weight_sum[:, None]).astype(np.float32)


def extract_esm2_single_sequence(
        protein_id: str,
        seq: str,
        model,
        alphabet,
        device: torch.device,
        model_layer: int,
        window_size: int = 1022,
        overlap: int = 200,
        min_window_len: int = 10,
) -> np.ndarray:
    if window_size > 1022:
        raise ValueError("ESM2 window_size must be <= 1022.")

    batch_converter = alphabet.get_batch_converter()
    model.eval()

    seq = clean_protein_sequence(seq)
    seq_len = len(seq)

    def encode_one(seq_id: str, sub_seq: str) -> np.ndarray:
        _, _, tokens = batch_converter([(seq_id, sub_seq)])
        tokens = tokens.to(device)

        with torch.no_grad():
            out = model(tokens, repr_layers=[model_layer])

        emb = out["representations"][model_layer][0, 1:len(sub_seq) + 1].cpu().numpy()

        del out, tokens
        clear_memory()
        return emb.astype(np.float32)

    if seq_len <= window_size:
        return encode_one(protein_id, seq)

    windows, starts = build_windows(seq, window_size, overlap, min_window_len)
    all_embs = [
        encode_one(f"{protein_id}_win{i}", window_seq)
        for i, window_seq in enumerate(windows)
    ]
    return fuse_window_embeddings(all_embs, starts, seq_len, overlap)


def extract_prott5_single_sequence(
        protein_id: str,
        seq: str,
        tokenizer,
        model,
        device: torch.device,
        window_size: int = 1000,
        overlap: int = 200,
        min_window_len: int = 10,
) -> np.ndarray:
    model.eval()

    seq = clean_protein_sequence(seq)
    seq_len = len(seq)

    def encode_one(sub_seq: str) -> np.ndarray:
        spaced_seq = " ".join(list(sub_seq))
        inputs = tokenizer(
            spaced_seq,
            return_tensors="pt",
            add_special_tokens=True,
            padding=True,
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad():
            output = model(input_ids=input_ids, attention_mask=attention_mask)

        hidden = output.last_hidden_state[0].cpu().numpy()
        emb = hidden[:len(sub_seq)]

        del inputs, input_ids, attention_mask, output
        clear_memory()
        return emb.astype(np.float32)

    if seq_len <= window_size:
        return encode_one(seq)

    windows, starts = build_windows(seq, window_size, overlap, min_window_len)
    all_embs = [encode_one(window_seq) for window_seq in windows]
    return fuse_window_embeddings(all_embs, starts, seq_len, overlap)


def extract_concat_embeddings(
        sequences: List[Tuple[str, str]],
        esm2_model,
        esm2_alphabet,
        esm2_layer: int,
        prott5_tokenizer,
        prott5_model,
        device: torch.device,
        cfg: Dict[str, object],
) -> Dict[str, Dict[str, object]]:
    results = {}
    total = len(sequences)

    for idx, (protein_id, seq) in enumerate(sequences, start=1):
        seq = clean_protein_sequence(seq)
        print(f"\n[{idx}/{total}] Processing {protein_id}, length={len(seq)}")

        esm2_feat = extract_esm2_single_sequence(
            protein_id=protein_id,
            seq=seq,
            model=esm2_model,
            alphabet=esm2_alphabet,
            device=device,
            model_layer=esm2_layer,
            window_size=cfg["esm2_window"],
            overlap=cfg["esm2_overlap"],
            min_window_len=cfg["min_window_len"],
        )

        prott5_feat = extract_prott5_single_sequence(
            protein_id=protein_id,
            seq=seq,
            tokenizer=prott5_tokenizer,
            model=prott5_model,
            device=device,
            window_size=cfg["prott5_window"],
            overlap=cfg["prott5_overlap"],
            min_window_len=cfg["min_window_len"],
        )

        if esm2_feat.shape[0] != prott5_feat.shape[0]:
            raise ValueError(
                f"{protein_id} length mismatch: "
                f"ESM2={esm2_feat.shape}, ProtT5={prott5_feat.shape}, seq_len={len(seq)}"
            )

        concat_feat = np.concatenate([esm2_feat, prott5_feat], axis=1).astype(np.float32)
        results[protein_id] = {"seq": seq, "seq_feat": concat_feat}

        print(
            f"{protein_id} done: "
            f"ESM2 {esm2_feat.shape} + ProtT5 {prott5_feat.shape} "
            f"=> concat {concat_feat.shape}"
        )

        del esm2_feat, prott5_feat, concat_feat
        clear_memory()

    return results


def load_models(cfg: Dict[str, object], device: torch.device):
    import esm
    from transformers import T5EncoderModel, T5Tokenizer

    print(f"Loading ESM2 model: {cfg['esm2_model_name']}")
    esm2_model, esm2_alphabet = esm.pretrained.load_model_and_alphabet(cfg["esm2_model_name"])
    esm2_model = esm2_model.to(device)
    esm2_model.eval()

    print(f"Loading ProtT5 model: {cfg['prott5_model_name']}")
    prott5_tokenizer = T5Tokenizer.from_pretrained(
        cfg["prott5_model_name"],
        do_lower_case=False,
    )
    prott5_model = T5EncoderModel.from_pretrained(cfg["prott5_model_name"])
    prott5_model = prott5_model.to(device)
    prott5_model.eval()

    return esm2_model, esm2_alphabet, prott5_tokenizer, prott5_model


def save_embeddings(embeddings_dict: Dict[str, Dict[str, object]], output_dir: str) -> int:
    count = 0
    name_list = []

    for full_id, result in embeddings_dict.items():
        clean_id = full_id.replace(">", "").replace("<", "").replace(":", "")

        if "_" in clean_id and clean_id.count("_") >= 1:
            parts = clean_id.split("_")
            pdb_id = "_".join(parts[:-1])
            chain = parts[-1]
        else:
            pdb_id = clean_id
            chain = "A"

        save_name = f"{count:04d}_{pdb_id}_{chain}.npz"

        if save_name in name_list:
            print(f"Skipping duplicate file name: {save_name}")
            continue

        name_list.append(save_name)
        save_path = os.path.join(output_dir, save_name)

        np.savez_compressed(
            save_path,
            pdb_id=pdb_id,
            chain=chain,
            seq=result["seq"],
            seq_feat=result["seq_feat"],
        )

        count += 1
        print(
            f"======>{count}: {pdb_id}_{chain} saved, "
            f"length={len(result['seq'])}, feature_shape={result['seq_feat'].shape}"
        )

    return count


def main() -> None:
    cfg = CONFIG
    input_file = cfg["input_file"]
    output_dir = cfg["output_dir"]

    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file does not exist: {input_file}")

    os.makedirs(output_dir, exist_ok=True)

    print("Parsing input file...")
    data = parse_four_line_format(input_file)
    print(f"Loaded {len(data)} protein sequences.")

    device = require_cuda_device()
    print(f"Using device: {device}")

    models = load_models(cfg, device)
    esm2_model, esm2_alphabet, prott5_tokenizer, prott5_model = models

    print("Extracting ESM2 + ProtT5 concat embeddings...")
    embeddings_dict = extract_concat_embeddings(
        sequences=data,
        esm2_model=esm2_model,
        esm2_alphabet=esm2_alphabet,
        esm2_layer=cfg["esm2_layer"],
        prott5_tokenizer=prott5_tokenizer,
        prott5_model=prott5_model,
        device=device,
        cfg=cfg,
    )

    print("\nSaving features...")
    count = save_embeddings(embeddings_dict, output_dir)
    print(f"\nDone! Saved {count} .npz files to '{output_dir}/'")


if __name__ == "__main__":
    main()
