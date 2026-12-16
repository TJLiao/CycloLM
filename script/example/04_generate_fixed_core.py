import csv
import json
import sys
from collections import Counter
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

    "CYC_TYPE": "MC",
    "LENGTH": 10,
    "CORE": "ACDEF",
    "CORE_START": 0,

    "TARGET_UNIQUE": 10000,
    "BATCH_SIZE": 1500,
    "MAX_GENERATE": 200000,
    "TEMPERATURE": 1.0,
    "SEED": 37,

    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "fixed_core_ACDEF"),
    "ID_PREFIX": "ACDEF_MC10",

    "TEST_MODE": False,
    "TEST_TARGET_UNIQUE": 50,
    "TEST_BATCH_SIZE": 64,
}

AA_IDS = [VOCAB[a] for a in AMINO_ACIDS]
ID2AA = {VOCAB[a]: a for a in AMINO_ACIDS}


def load_model(cfg):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CycloLM(model_size=cfg["MODEL_SIZE"])
    state = torch.load(cfg["CHECKPOINT"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(cfg["DEVICE"]).eval()
    print(f"[model] {cfg['CHECKPOINT']}  size={cfg['MODEL_SIZE']}  device={cfg['DEVICE']}")
    return model


@torch.no_grad()
def generate_batch(model, cyc_type, length, core, core_start, n, temperature, device, gen):
    core_idx = list(range(core_start, core_start + len(core)))
    free_idx = [i for i in range(length) if i not in core_idx]

    ids = torch.full((n, 2 + length), MASK_IDX, dtype=torch.long, device=device)
    ids[:, 0] = CLS_IDX
    ids[:, 1] = VOCAB[f"[{cyc_type}]"]
    for k, aa_char in enumerate(core):
        ids[:, 2 + core_start + k] = VOCAB[aa_char]
    am = torch.ones_like(ids)
    ar = torch.arange(n, device=device)
    aa = torch.tensor(AA_IDS, device=device)
    free = torch.tensor(free_idx, device=device)

    order = torch.rand(n, len(free_idx), device=device, generator=gen).argsort(dim=1)
    for step in range(len(free_idx)):
        pos = free[order[:, step]] + 2
        logits = model(ids, am)[ar, pos].float()[:, aa]
        probs = F.softmax(logits / temperature, dim=-1)
        pick = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        ids[ar, pos] = aa[pick]
    return ["".join(ID2AA[t] for t in row) for row in ids[:, 2:].tolist()]


def split_linker(seq, core, core_start):
    return seq[:core_start] + seq[core_start + len(core):]


def main():
    cfg = CONFIG
    core, core_start = cfg["CORE"], cfg["CORE_START"]
    length, cyc_type = cfg["LENGTH"], cfg["CYC_TYPE"]

    bad = [c for c in core if c not in AMINO_ACIDS]
    if bad:
        raise ValueError(f"CORE contains non-canonical residues: {bad}")
    if core_start < 0 or core_start + len(core) > length:
        raise ValueError("CORE_START and CORE exceed the sequence length")
    if len(core) >= length:
        raise ValueError("CORE must be shorter than LENGTH so that linker positions exist")

    target = cfg["TEST_TARGET_UNIQUE"] if cfg["TEST_MODE"] else cfg["TARGET_UNIQUE"]
    batch = cfg["TEST_BATCH_SIZE"] if cfg["TEST_MODE"] else cfg["BATCH_SIZE"]
    out_dir = Path(cfg["OUT_DIR"])
    if cfg["TEST_MODE"]:
        out_dir = out_dir.parent / (out_dir.name.rstrip("/") + "_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    log = [f"=== CycloLM fixed-core generation started {datetime.now().isoformat()} ===",
           f"CONFIG: {json.dumps(cfg, indent=2, ensure_ascii=False)}"]
    n_free = length - len(core)
    print(f"{cyc_type} L={length}  core={core}@{core_start + 1}-{core_start + len(core)}  "
          f"linker={n_free} AA  target {target} unique sequences")

    device = cfg["DEVICE"]
    model = load_model(cfg)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["SEED"])

    seen = {}
    consumed = 0
    while len(seen) < target and consumed < cfg["MAX_GENERATE"]:
        seqs = generate_batch(model, cyc_type, length, core, core_start, batch,
                              cfg["TEMPERATURE"], device, gen)
        for s in seqs:
            if s[core_start:core_start + len(core)] != core:
                raise RuntimeError(f"Core was modified: {s}")
            consumed += 1
            seen.setdefault(s, None)
            if len(seen) >= target:
                break
        msg = f"  inspected {consumed}, unique {len(seen)}/{target}"
        print(msg)
        log.append(msg)

    unique = list(seen)
    if len(unique) < target:
        msg = f"Warning: reached MAX_GENERATE={cfg['MAX_GENERATE']} with only {len(unique)} unique sequences"
        print(msg)
        log.append(msg)

    dup_rate = 1 - len(unique) / consumed
    msg = f"Inspected {consumed} -> unique {len(unique)}, duplicate rate {dup_rate:.4f}"
    print(msg)
    log.append(msg)

    pll, pll_per_aa = compute_pll(model, cyc_type, unique, device)

    out_path = out_dir / "linker_sequences.tsv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "cyc_type", "length", "sequence", "core", "linker", "pll", "pll_per_aa"])
        for i, s in enumerate(unique, 1):
            w.writerow([f"{cfg['ID_PREFIX']}_{i:05d}", cyc_type, length, s, core,
                        split_linker(s, core, core_start),
                        f"{pll[i - 1]:.6f}", f"{pll_per_aa[i - 1]:.6f}"])

    linkers = [split_linker(s, core, core_start) for s in unique]
    overall = Counter("".join(linkers))
    total = sum(overall.values())
    with open(out_dir / "linker_aa_composition.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["aa", "overall_freq"] + [f"linker_pos{j + 1}_freq" for j in range(n_free)])
        for a in AMINO_ACIDS:
            per_pos = [sum(1 for l in linkers if l[j] == a) / len(linkers) for j in range(n_free)]
            w.writerow([a, f"{overall[a] / total:.4f}"] + [f"{x:.4f}" for x in per_pos])

    n_cys = sum(1 for l in linkers if "C" in l)
    msg = f"Sequences with Cys in the linker: {n_cys}/{len(unique)} ({n_cys / len(unique) * 100:.1f}%), unfiltered"
    print(msg)
    log.append(msg)
    top = ", ".join(f"{a}:{overall[a] / total:.3f}" for a, _ in overall.most_common(5))
    msg = f"Five most frequent linker residues: {top}"
    print(msg)
    log.append(msg)
    msg = f"Mean PLL per AA: {pll_per_aa.mean():.4f}"
    print(msg)
    log.append(msg)

    (out_dir / "generation_log.txt").write_text("\n".join(log), encoding="utf-8")
    print(f"\n=== Done: {len(unique)} sequences ===\nOutput: {out_path}")


if __name__ == "__main__":
    main()
