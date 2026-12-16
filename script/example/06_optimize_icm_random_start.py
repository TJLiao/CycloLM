import random
import sys
from collections import Counter
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, AMINO_ACIDS, VOCAB, CLS_IDX, MASK_IDX
from scoring import compute_pll

CONFIG = {
    "CHECKPOINT": str(REPO_ROOT / "weights" / "best_model.pt"),
    "MODEL_SIZE": "small",
    "STRICT_LOAD": True,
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

    "INIT_MODE": "sample",
    "INIT_TEMPERATURE": 1.0,

    "N_SEEDS": 2000,
    "MAX_STEPS": 200,

    "OUT_DIR": str(Path(__file__).resolve().parent / "runs" / "icm_random_start"),
}


class CycloLMScorer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.aa_chars = None
        self.aa_idx = None

    def load_model(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        model = CycloLM(model_size=self.cfg["MODEL_SIZE"])
        state_dict = torch.load(self.cfg["CHECKPOINT"], map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=self.cfg["STRICT_LOAD"])
        model.eval()
        model.to(self.cfg["DEVICE"])
        self.model = model
        self.aa_chars = list(AMINO_ACIDS)
        self.aa_idx = torch.tensor([VOCAB[a] for a in self.aa_chars], device=self.cfg["DEVICE"])

    def _build_base_ids(self, cyc_type, sequence):
        return [CLS_IDX, VOCAB[f"[{cyc_type}]"]] + [VOCAB[aa] for aa in sequence]

    def choose_aa(self, cyc_type, sequence, pos, temperature, rng, extra_masked=()):
        base_ids = self._build_base_ids(cyc_type, "".join(sequence))
        token_pos = 2 + pos
        ids = base_ids.copy()
        ids[token_pos] = MASK_IDX
        for q in extra_masked:
            ids[2 + q] = MASK_IDX
        input_ids = torch.tensor([ids], device=self.cfg["DEVICE"])
        with torch.no_grad():
            logits = self.model(input_ids, torch.ones_like(input_ids))

        aa_logits = logits[0, token_pos, self.aa_idx]

        if temperature <= 0:
            return self.aa_chars[int(aa_logits.argmax().item())]

        probs = torch.softmax(aa_logits / temperature, dim=-1).tolist()
        r = rng.random()
        acc = 0.0
        for aa, p in zip(self.aa_chars, probs):
            acc += p
            if r < acc:
                return aa
        return self.aa_chars[-1]


def random_start(scorer, cyc_type, wt_sequence, free_positions, rng, init_mode, init_temperature):
    seq = list(wt_sequence)
    if init_mode == "uniform":
        for pos in free_positions:
            seq[pos] = rng.choice(scorer.aa_chars)
        return seq

    order = list(free_positions)
    rng.shuffle(order)
    remaining = set(free_positions)
    for pos in order:
        remaining.discard(pos)
        seq[pos] = scorer.choose_aa(cyc_type, seq, pos, init_temperature, rng, extra_masked=remaining)
    return seq


def run_icm_random_start(scorer, cyc_type, wt_sequence, free_positions, seed, max_steps,
                         init_mode, init_temperature):
    rng = random.Random(seed)
    seq = random_start(scorer, cyc_type, wt_sequence, free_positions, rng, init_mode, init_temperature)

    not_converged = set(free_positions)
    steps = 0

    while not_converged and steps < max_steps:
        pos = rng.choice(list(not_converged))
        new_aa = scorer.choose_aa(cyc_type, seq, pos, 0.0, rng)
        steps += 1

        if new_aa != seq[pos]:
            seq[pos] = new_aa
            not_converged = set(free_positions)
        else:
            not_converged.discard(pos)

    converged = (len(not_converged) == 0)
    return "".join(seq), steps, converged


def process_candidate(scorer, cand, cfg, out_dir):
    name = cand["name"]
    cyc_type = cand["cyc_type"]
    wt_seq = cand["wt_sequence"]
    free_positions = cand["free_positions"]
    init_mode = cfg["INIT_MODE"]
    init_temperature = cfg["INIT_TEMPERATURE"]

    print(f"\n=== {name} | WT={wt_seq} | free positions={free_positions} | "
          f"init={init_mode}" + (f" (T={init_temperature:g})" if init_mode == "sample" else "") + " ===")

    records = []
    for seed in range(cfg["N_SEEDS"]):
        seq, steps, converged = run_icm_random_start(
            scorer, cyc_type, wt_seq, free_positions, seed, cfg["MAX_STEPS"],
            init_mode, init_temperature,
        )
        records.append({"seed": seed, "sequence": seq, "steps": steps, "converged": converged})
        if (seed + 1) % 20 == 0:
            print(f"  seed {seed + 1}/{cfg['N_SEEDS']} done")

    n_not_converged = sum(1 for r in records if not r["converged"])
    if n_not_converged:
        print(f"  Warning: {n_not_converged} seeds did not converge within {cfg['MAX_STEPS']} steps")

    unique_seqs = Counter(r["sequence"] for r in records)
    print(f"  {cfg['N_SEEDS']} seeds converged to {len(unique_seqs)} unique sequences")
    print(f"  Top 5 by count: {unique_seqs.most_common(5)}")

    print(f"  Computing PLL for WT and {len(unique_seqs)} unique sequences...")
    all_seqs = [wt_seq] + list(unique_seqs)
    pll, pll_per_aa = compute_pll(scorer.model, cyc_type, all_seqs, cfg["DEVICE"])
    score = {s: (pll[i], pll_per_aa[i]) for i, s in enumerate(all_seqs)}

    seed_steps = {}
    for r in records:
        seed_steps.setdefault(r["sequence"], []).append(r["steps"])

    table_path = out_dir / f"{name}_icm_random_start_{init_mode}_candidates.tsv"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("sequence\ttag\tcount\tpll\tpll_per_aa\tavg_steps_to_converge\n")
        f.write(f"{wt_seq}\tWT\t\t{score[wt_seq][0]:.6f}\t{score[wt_seq][1]:.6f}\t\n")
        for seq, count in unique_seqs.most_common():
            avg_steps = sum(seed_steps[seq]) / len(seed_steps[seq])
            f.write(f"{seq}\tICM\t{count}\t{score[seq][0]:.6f}\t{score[seq][1]:.6f}\t{avg_steps:.1f}\n")
    print(f"  Output: {table_path}")


def main():
    cfg = CONFIG
    if cfg["INIT_MODE"] not in ("sample", "uniform"):
        raise ValueError("INIT_MODE must be 'sample' or 'uniform'")
    if cfg["INIT_MODE"] == "sample" and cfg["INIT_TEMPERATURE"] <= 0:
        raise ValueError("INIT_TEMPERATURE must be > 0 when INIT_MODE is 'sample'")

    out_dir = Path(cfg["OUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = CycloLMScorer(cfg)
    scorer.load_model()
    print(f"Model loaded: {cfg['CHECKPOINT']}")

    for cand in cfg["CANDIDATES"]:
        process_candidate(scorer, cand, cfg, out_dir)

    print("\n=== All done ===")


if __name__ == "__main__":
    main()
