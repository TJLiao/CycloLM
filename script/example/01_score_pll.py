from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, MIN_AA, MAX_AA
from scoring import compute_pll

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
    "BATCH_SIZE": 512,
    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "pll"),
}

TYPES = ["MC", "SS", "IP"]
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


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
    return df[["id", "cyc_type", "sequence", "length"]]


def main():
    cfg = CONFIG
    out_dir = Path(cfg["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg)

    for name, spec in cfg["DATASETS"].items():
        df = load_table(name, spec)
        pll, pll_per_aa = compute_pll(
            model, df["cyc_type"].tolist(), df["sequence"].tolist(),
            cfg["DEVICE"], batch_size=cfg["BATCH_SIZE"],
        )
        df["pll"] = pll.round(6)
        df["pll_per_aa"] = pll_per_aa.round(6)
        out_path = out_dir / f"pll_{name}.tsv"
        df.to_csv(out_path, sep="\t", index=False)
        print(f"[{name}] wrote {out_path}")
        summary = df.groupby("cyc_type")["pll_per_aa"].agg(["count", "mean"])
        for cyc_type, row in summary.iterrows():
            print(f"  {cyc_type}: n={int(row['count']):,}, mean PLL per AA = {row['mean']:.4f}")


if __name__ == "__main__":
    main()
