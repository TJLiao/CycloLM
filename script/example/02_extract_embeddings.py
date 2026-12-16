from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, VOCAB, PAD_IDX, MIN_AA, MAX_AA

CONFIG = {
    "CHECKPOINT": str(REPO_ROOT / "weights" / "best_model.pt"),
    "MODEL_SIZE": "small",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "DATASETS": {
        "CPSea_PDB": {
            "path": str(REPO_ROOT / "data" / "processed" / "CPSea_PDB" / "cpsea_pdb_sequences_test1.tsv"),
            "cyc_col": "cyclic_token",
            "exclude_types": [],
        },
        "Test2": {
            "path": str(REPO_ROOT / "data" / "processed" / "clean_cpset_cyclicpepedia" / "test2_sequences.tsv"),
            "cyc_col": "type",
            "exclude_types": ["IP"],
        },
    },
    "FIXED_TYPES": ["MC", "SS", "IP"],
    "BATCH_SIZE": 512,
    "NUM_WORKERS": 4,
    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "embeddings"),
}

TYPES = ["MC", "SS", "IP"]
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
MAX_LEN = 2 + MAX_AA


class PeptideDataset(Dataset):
    def __init__(self, df, cyc_types_in=None):
        df = df.reset_index(drop=True)
        self.ids = df["id"].tolist()
        self.cyc_types = df["cyc_type"].tolist()
        self.sequences = df["sequence"].tolist()
        self.lengths = [len(s) for s in self.sequences]
        self.cyc_types_in = list(cyc_types_in) if cyc_types_in is not None else self.cyc_types

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        tokens = ["[CLS]", f"[{self.cyc_types_in[idx]}]"] + list(self.sequences[idx])
        input_ids = [VOCAB[t] for t in tokens]
        pad_len = MAX_LEN - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        input_ids = input_ids + [PAD_IDX] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def load_model(cfg):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CycloLM(model_size=cfg["MODEL_SIZE"])
    state = torch.load(cfg["CHECKPOINT"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(cfg["DEVICE"]).eval()
    print(f"Loaded model: {cfg['CHECKPOINT']} (size={cfg['MODEL_SIZE']}, device={cfg['DEVICE']})")
    return model


def load_table(name, spec):
    df = pd.read_csv(spec["path"], sep="\t", keep_default_na=False)
    n_read = len(df)
    df["cyc_type"] = df[spec["cyc_col"]].astype(str).str.strip("[]").str.upper()
    df = df[df["cyc_type"].isin(TYPES)]
    if spec["exclude_types"]:
        df = df[~df["cyc_type"].isin(spec["exclude_types"])]
    if "id" not in df.columns:
        df["id"] = df.index.astype(str)
    df = df[df["sequence"].apply(lambda s: len(s) > 0 and set(s) <= VALID_AA)]
    df = df.assign(length=df["sequence"].str.len())
    df = df[(df["length"] >= MIN_AA) & (df["length"] <= MAX_AA)].reset_index(drop=True)
    print(f"[{name}] read {n_read:,} rows, kept {len(df):,} "
          f"(types {TYPES} minus {spec['exclude_types']}, canonical AA only, {MIN_AA}-{MAX_AA} AA)")
    return df


@torch.no_grad()
def extract_embeddings(model, dataset, cfg):
    device = torch.device(cfg["DEVICE"])
    loader = DataLoader(dataset, batch_size=cfg["BATCH_SIZE"], shuffle=False,
                        num_workers=cfg["NUM_WORKERS"], pin_memory=(device.type == "cuda"))
    chunks = []
    for batch in tqdm(loader, desc="  Extracting embeddings", leave=False, dynamic_ncols=True):
        reprs = model.get_representations(batch["input_ids"].to(device),
                                          batch["attention_mask"].to(device))
        chunks.append(reprs.cpu().float().numpy())
    return np.concatenate(chunks, axis=0)


def main():
    cfg = CONFIG
    out_dir = Path(cfg["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg)

    for name, spec in cfg["DATASETS"].items():
        print(f"\n=== {name} ===")
        df = load_table(name, spec)

        dataset = PeptideDataset(df)
        emb = extract_embeddings(model, dataset, cfg)
        np.save(out_dir / f"embeddings_cycloLM_{name}.npy", emb)
        meta = pd.DataFrame({"id": dataset.ids, "cyc_type": dataset.cyc_types,
                             "sequence": dataset.sequences, "length": dataset.lengths})
        if "source" in df.columns:
            meta["source"] = df["source"].tolist()
        meta.to_csv(out_dir / f"metadata_cycloLM_{name}.tsv", sep="\t", index=False)
        print(f"  True cyclization type: embeddings {emb.shape}")

        for fixed_type in cfg["FIXED_TYPES"]:
            fixed = PeptideDataset(df, cyc_types_in=[fixed_type] * len(df))
            emb_fixed = extract_embeddings(model, fixed, cfg)
            np.save(out_dir / f"embeddings_cycloLM_fixed{fixed_type}_{name}.npy", emb_fixed)
            meta.to_csv(out_dir / f"metadata_cycloLM_fixed{fixed_type}_{name}.tsv", sep="\t", index=False)
            print(f"  Fixed type {fixed_type}: embeddings {emb_fixed.shape}")


if __name__ == "__main__":
    main()
