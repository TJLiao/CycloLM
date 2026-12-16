import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, AMINO_ACIDS, VOCAB, CLS_IDX, MASK_IDX
from scoring import compute_pll

CONFIG = {
    "CHECKPOINT": str(REPO_ROOT / "weights" / "best_model.pt"),
    "MODEL_SIZE": "small",
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    "CANDIDATES": [
        {
            "name": "hiv_integrase_3AVB",
            "cyc_type": "MC",
            "wt_sequence": "DNLDSLKI",
            "free_positions": [2, 3, 4, 5],
        },
        {
            "name": "upain1_2NWN",
            "cyc_type": "SS",
            "wt_sequence": "CSWRGLENHRMC",
            "free_positions": [1, 5, 9, 10],
        },
    ],

    "TEMPERATURE": 0.0,
    "N_SAMPLES": 2000,
    "SEED": 37,

    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "single_pass"),
}

AA_IDX = [VOCAB[a] for a in AMINO_ACIDS]


def load_model(cfg):
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CycloLM(model_size=cfg["MODEL_SIZE"])
    state = torch.load(cfg["CHECKPOINT"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(cfg["DEVICE"]).eval()
    print(f"[model] {cfg['CHECKPOINT']}  size={cfg['MODEL_SIZE']}  device={cfg['DEVICE']}")
    return model


@torch.no_grad()
def single_pass_logits(model, cyc_type, wt_sequence, free_positions, device):
    ids = [CLS_IDX, VOCAB[f"[{cyc_type}]"]] + [VOCAB[aa] for aa in wt_sequence]
    for pos in free_positions:
        ids[2 + pos] = MASK_IDX
    x = torch.tensor([ids], device=device)
    logits = model(x, torch.ones_like(x))[0].float()
    rows = torch.tensor([2 + p for p in free_positions], device=device)
    cols = torch.tensor(AA_IDX, device=device)
    return logits[rows][:, cols]


def process_candidate(model, cand, cfg, out_dir):
    name = cand["name"]
    cyc_type = cand["cyc_type"]
    wt_seq = cand["wt_sequence"]
    free_positions = cand["free_positions"]
    temperature = cfg["TEMPERATURE"]
    device = cfg["DEVICE"]
    suffix = f"_T{temperature:g}" if temperature > 0 else ""

    print(f"\n=== {name} | WT={wt_seq} | free positions={free_positions} | T={temperature:g} ===")

    logits = single_pass_logits(model, cyc_type, wt_seq, free_positions, device)

    counts = Counter()
    if temperature <= 0:
        picks = logits.argmax(dim=-1).tolist()
        seq = list(wt_seq)
        for pos, k in zip(free_positions, picks):
            seq[pos] = AMINO_ACIDS[k]
        counts["".join(seq)] += 1
    else:
        gen = torch.Generator(device=device)
        gen.manual_seed(cfg["SEED"])
        probs = F.softmax(logits / temperature, dim=-1)
        picks = torch.multinomial(probs, cfg["N_SAMPLES"], replacement=True, generator=gen).t().tolist()
        for row in picks:
            seq = list(wt_seq)
            for pos, k in zip(free_positions, row):
                seq[pos] = AMINO_ACIDS[k]
            counts["".join(seq)] += 1

    print(f"  {sum(counts.values())} samples, {len(counts)} unique sequences")
    print(f"  Top 5 by count: {counts.most_common(5)}")

    all_seqs = [wt_seq] + [s for s in counts if s != wt_seq]
    pll, pll_per_aa = compute_pll(model, cyc_type, all_seqs, device)
    score = {s: (pll[i], pll_per_aa[i]) for i, s in enumerate(all_seqs)}

    table_path = out_dir / f"{name}_single_pass_candidates{suffix}.tsv"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("sequence\ttag\tcount\tpll\tpll_per_aa\n")
        f.write(f"{wt_seq}\tWT\t\t{score[wt_seq][0]:.6f}\t{score[wt_seq][1]:.6f}\n")
        for seq, count in counts.most_common():
            f.write(f"{seq}\tSINGLE_PASS\t{count}\t{score[seq][0]:.6f}\t{score[seq][1]:.6f}\n")
    print(f"  Output: {table_path}")


def main():
    cfg = CONFIG
    if cfg["TEMPERATURE"] < 0:
        raise ValueError("TEMPERATURE must be >= 0")

    out_dir = Path(cfg["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(cfg)
    for cand in cfg["CANDIDATES"]:
        process_candidate(model, cand, cfg, out_dir)

    print("\n=== All done ===")


if __name__ == "__main__":
    main()
