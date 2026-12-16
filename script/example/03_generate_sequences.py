import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, VOCAB, AMINO_ACIDS, MASK_IDX, CLS_IDX
from scoring import compute_pll

CONFIG = {
    "CHECKPOINT": str(REPO_ROOT / "weights" / "best_model.pt"),
    "MODEL_SIZE": "small",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    "CYC_TYPES": ["MC", "SS", "IP"],
    "LENGTHS": list(range(5, 17)),
    "NUM_SAMPLES_PER_LENGTH": 100,
    "TEMPERATURE": 1.0,
    "SEED": 37,

    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "generation"),

    "TEST_MODE": False,
    "TEST_LENGTHS": [8, 12],
    "TEST_NUM_SAMPLES": 4,
}

AA_IDS = [VOCAB[a] for a in AMINO_ACIDS]
ID2AA = {VOCAB[a]: a for a in AMINO_ACIDS}
TERMINI = {"MC": None, "SS": ("C", "C"), "IP": ("K", "D")}


def termini_ok(cyc_type: str, seq: str) -> bool:
    t = TERMINI[cyc_type]
    return True if t is None else (seq[0] == t[0] and seq[-1] == t[1])


def load_model(cfg):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CycloLM(model_size=cfg["MODEL_SIZE"])
    state = torch.load(cfg["CHECKPOINT"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(cfg["DEVICE"]).eval()
    print(f"[model] {cfg['CHECKPOINT']}  size={cfg['MODEL_SIZE']}  device={cfg['DEVICE']}")
    return model


@torch.no_grad()
def generate_iterative(model, cyc_type, length, n, temperature, device, gen):
    ids = torch.full((n, 2 + length), MASK_IDX, dtype=torch.long, device=device)
    ids[:, 0] = CLS_IDX
    ids[:, 1] = VOCAB[f"[{cyc_type}]"]
    am = torch.ones_like(ids)
    ar = torch.arange(n, device=device)
    aa = torch.tensor(AA_IDS, device=device)

    order = torch.rand(n, length, device=device, generator=gen).argsort(dim=1)
    for step in range(length):
        pos = order[:, step] + 2
        logits = model(ids, am)[ar, pos].float()[:, aa]
        probs = F.softmax(logits / temperature, dim=-1)
        pick = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        ids[ar, pos] = aa[pick]
    return ["".join(ID2AA[t] for t in row) for row in ids[:, 2:].tolist()]


def main():
    cfg = CONFIG
    lengths = cfg["TEST_LENGTHS"] if cfg["TEST_MODE"] else cfg["LENGTHS"]
    n = cfg["TEST_NUM_SAMPLES"] if cfg["TEST_MODE"] else cfg["NUM_SAMPLES_PER_LENGTH"]
    out_dir = Path(cfg["OUT_DIR"])
    if cfg["TEST_MODE"]:
        out_dir = out_dir.parent / (out_dir.name + "_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    log = [f"=== CycloLM generation (iterative) started {datetime.now().isoformat()} ===",
           f"CONFIG: {json.dumps(cfg, indent=2, ensure_ascii=False)}"]
    print(f"{len(cfg['CYC_TYPES'])} types x {len(lengths)} lengths x {n} sequences = "
          f"{len(cfg['CYC_TYPES']) * len(lengths) * n} sequences")

    device = cfg["DEVICE"]
    model = load_model(cfg)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["SEED"])

    records, summary = [], []
    for cyc_type in cfg["CYC_TYPES"]:
        for length in lengths:
            seqs = generate_iterative(model, cyc_type, length, n, cfg["TEMPERATURE"], device, gen)
            pll, pll_per_aa = compute_pll(model, cyc_type, seqs, device)
            n_unique = len(set(seqs))
            n_term = sum(termini_ok(cyc_type, s) for s in seqs)
            summary.append({
                "cyc_type": cyc_type, "length": length, "n": n, "n_unique": n_unique,
                "dup_rate": round(1 - n_unique / n, 4),
                "termini_ok_rate": round(n_term / n, 4),
                "mean_pll_per_aa": round(float(pll_per_aa.mean()), 4),
            })
            msg = (f"[{cyc_type}] L={length}: unique {n_unique}/{n}, termini ok {n_term}/{n}, "
                   f"mean PLL per AA {pll_per_aa.mean():.4f}")
            print(msg)
            log.append(msg)
            for i, s in enumerate(seqs):
                records.append({"cyc_type": cyc_type, "length": length, "sample_index": i + 1,
                                "sequence": s, "pll": round(float(pll[i]), 6),
                                "pll_per_aa": round(float(pll_per_aa[i]), 6)})

    out_path = out_dir / "cycloLM_mc_ss_ip_generated_sequences.tsv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(records)

    with open(out_dir / "generation_summary.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(summary)

    for ct in ("SS", "IP"):
        if ct in cfg["CYC_TYPES"]:
            tot = [r for r in records if r["cyc_type"] == ct]
            ok = sum(termini_ok(ct, r["sequence"]) for r in tot)
            msg = f"[{ct}] termini ok {ok}/{len(tot)} ({ok / len(tot) * 100:.1f}%)"
            print(msg)
            log.append(msg)

    (out_dir / "generation_log.txt").write_text("\n".join(log), encoding="utf-8")
    print(f"\n=== Done: {len(records)} sequences ===\nOutput: {out_path}")


if __name__ == "__main__":
    main()
