import random
from typing import Optional
import torch
from torch.utils.data import Dataset
import pandas as pd

from model import (
    VOCAB, PAD_IDX, MASK_IDX, CLS_IDX,
    CYCLIC_IDXS, MIN_AA, MAX_AA, AMINO_ACIDS
)


def tokenize(cyclic_token: str, sequence: str) -> list[int]:
    ids = [CLS_IDX, VOCAB[cyclic_token]]
    for aa in sequence:
        ids.append(VOCAB[aa])
    return ids


def collate_batch(batch: list[dict]) -> dict:
    B = len(batch)
    L = max(item["input_ids"].size(0) for item in batch)
    input_ids      = torch.full((B, L), PAD_IDX, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    labels         = torch.full((B, L), -100, dtype=torch.long)
    mask_positions = torch.zeros((B, L), dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["input_ids"].size(0)
        input_ids[i, :n]      = item["input_ids"]
        attention_mask[i, :n] = 1
        labels[i, :n]         = item["labels"]
        mask_positions[i, :n] = item["mask_positions"]
    return {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "labels":         labels,
        "mask_positions": mask_positions,
    }


ROTATION_AUGMENT_CYC_TOKEN = "[MC]"


def maybe_rotate_sequence(cyclic_token: str, sequence: str, rng=random) -> str:
    if cyclic_token != ROTATION_AUGMENT_CYC_TOKEN:
        return sequence
    seq_len = len(sequence)
    if seq_len <= 1:
        return sequence
    offset = rng.randrange(seq_len)
    if offset == 0:
        return sequence
    return sequence[offset:] + sequence[:offset]


AA_IDXS = [VOCAB[aa] for aa in AMINO_ACIDS]

NON_MASKABLE = {PAD_IDX, MASK_IDX, CLS_IDX} | CYCLIC_IDXS


def apply_mlm_masking(
    input_ids: torch.Tensor,
    rng=random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = input_ids.size(0)

    maskable_positions = [
        i for i in range(seq_len)
        if input_ids[i].item() not in NON_MASKABLE
    ]

    n_aa   = len(maskable_positions)
    n_mask = rng.randint(1, n_aa) if n_aa > 0 else 0

    selected = rng.sample(maskable_positions, n_mask) if n_mask > 0 else []
    selected_set = set(selected)

    masked_ids = input_ids.clone()
    labels     = torch.full((seq_len,), fill_value=-100, dtype=torch.long)

    for pos in selected:
        labels[pos]     = input_ids[pos]
        masked_ids[pos] = MASK_IDX

    mask_positions = torch.zeros(seq_len, dtype=torch.bool)
    for pos in selected_set:
        mask_positions[pos] = True

    return masked_ids, labels, mask_positions


class CPSeaDataset(Dataset):

    def __init__(self, tsv_path: str, fixed_seed: Optional[int] = None):
        self.fixed_seed = fixed_seed

        df = pd.read_csv(tsv_path, sep="\t", keep_default_na=False)
        required_cols = {"cyclic_token", "sequence"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"TSV is missing columns: {missing}")

        seq_len = df["sequence"].str.len()
        n_before = len(df)
        df = df[(seq_len >= MIN_AA) & (seq_len <= MAX_AA)].reset_index(drop=True)
        n_after = len(df)
        if n_before != n_after:
            print(f"[Dataset] Filtered out {n_before - n_after:,} sequences outside "
                  f"{MIN_AA}-{MAX_AA} AA ({n_after:,} remaining)")

        self.cyclic_tokens = df["cyclic_token"].tolist()
        self.sequences     = df["sequence"].tolist()

        print(f"[Dataset] Loaded {len(self.sequences):,} sequences from {tsv_path}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        cyclic_token = self.cyclic_tokens[idx]
        sequence     = self.sequences[idx]

        rng = (random.Random(self.fixed_seed * 1_000_003 + idx)
               if self.fixed_seed is not None else random)

        sequence = maybe_rotate_sequence(cyclic_token, sequence, rng)

        token_ids = tokenize(cyclic_token, sequence)

        input_ids = torch.tensor(token_ids, dtype=torch.long)

        masked_ids, labels, mask_positions = apply_mlm_masking(input_ids, rng)

        return {
            "input_ids":      masked_ids,
            "labels":         labels,
            "mask_positions": mask_positions,
        }


if __name__ == "__main__":
    import os
    from torch.utils.data import DataLoader

    print("=== Tokenize test ===")
    ids = tokenize("[MC]", "ARLKPGWQ")
    tokens = [k for k, v in VOCAB.items() if v in ids]
    print(f"  Sequence length (incl. CLS+cyclic): {len(ids)}")
    print(f"  token ids: {ids}")

    print("\n=== Masking test ===")
    input_ids = torch.tensor(ids, dtype=torch.long)
    masked, labels, mask_pos = apply_mlm_masking(input_ids)

    id_to_token = {v: k for k, v in VOCAB.items()}
    original_tokens = [id_to_token[i.item()] for i in input_ids]
    masked_tokens   = [id_to_token[i.item()] for i in masked]

    print(f"  Original: {original_tokens}")
    print(f"  Masked:   {masked_tokens}")
    print(f"  Masked positions: {mask_pos.nonzero(as_tuple=True)[0].tolist()}")
    print(f"  labels (non -100): { {i: labels[i].item() for i in mask_pos.nonzero(as_tuple=True)[0].tolist()} }")

    print("\n=== Rotation augmentation test ===")
    test_seq = "ARLKPGWQ"
    mc_rotations = {maybe_rotate_sequence("[MC]", test_seq) for _ in range(200)}
    ss_rotations = {maybe_rotate_sequence("[SS]", test_seq) for _ in range(200)}
    ip_rotations = {maybe_rotate_sequence("[IP]", test_seq) for _ in range(200)}
    print(f"  MC over 200 draws: {len(mc_rotations)} distinct linearizations "
          f"(expect up to {len(test_seq)})")
    print(f"  SS over 200 draws: {len(ss_rotations)} distinct linearization(s) "
          f"(must be exactly 1, unrotated)")
    print(f"  IP over 200 draws: {len(ip_rotations)} distinct linearization(s) "
          f"(must be exactly 1, unrotated)")
    assert ss_rotations == {test_seq}, "SS must never be rotated"
    assert ip_rotations == {test_seq}, "IP must never be rotated"
    assert len(mc_rotations) > 1, "MC should show multiple rotations across draws"
    print("  OK: SS/IP unchanged, MC varies across draws")

    print("\n=== Variable masking ratio test ===")
    test_ids = tokenize("[MC]", "ARLKPGWQ")
    padded = torch.tensor(test_ids, dtype=torch.long)
    mask_counts = []
    for _ in range(500):
        _, _, mpos = apply_mlm_masking(padded)
        mask_counts.append(int(mpos.sum().item()))
    print(f"  n_aa=8, observed mask counts over 500 draws: "
          f"min={min(mask_counts)}, max={max(mask_counts)}, "
          f"mean={sum(mask_counts)/len(mask_counts):.2f}")
    print(f"  distinct counts seen: {sorted(set(mask_counts))} (expect 1..8)")
    assert min(mask_counts) == 1, "should sometimes mask only 1 position"
    assert max(mask_counts) == 8, "should sometimes mask all 8 AA positions"
    print("  OK: masking count spans the full 1..n_aa range, not a fixed ratio")

    DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "processed", "CPSea", "cpsea_train.tsv.gz")
    if os.path.exists(DATA_PATH):
        print("\n=== Dataset test ===")
        dataset = CPSeaDataset(DATA_PATH)
        loader  = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0,
                             collate_fn=collate_batch)
        batch   = next(iter(loader))
        print(f"  input_ids shape:      {batch['input_ids'].shape}")
        print(f"  attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  labels shape:         {batch['labels'].shape}")
        n_masked = (batch["labels"] != -100).sum().item()
        print(f"  Masked tokens in this batch: {n_masked}")
    else:
        print(f"\n[Skipping Dataset test] {DATA_PATH} not found")
