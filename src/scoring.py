import numpy as np
import torch
import torch.nn.functional as F

from model import VOCAB, PAD_IDX, MASK_IDX, CLS_IDX, AMINO_ACIDS

CYC_TYPES = ("MC", "SS", "IP")


def _encode(cyc_type, sequence):
    if cyc_type not in CYC_TYPES:
        raise ValueError(f"Unknown cyclization type: {cyc_type!r}")
    bad = [a for a in sequence if a not in AMINO_ACIDS]
    if bad or not sequence:
        raise ValueError(f"Invalid sequence: {sequence!r}")
    return [CLS_IDX, VOCAB[f"[{cyc_type}]"]] + [VOCAB[a] for a in sequence]


@torch.no_grad()
def compute_pll(model, cyc_types, sequences, device, batch_size=512):
    n_seq = len(sequences)
    if isinstance(cyc_types, str):
        cyc_types = [cyc_types] * n_seq
    if len(cyc_types) != n_seq:
        raise ValueError("cyc_types and sequences must have the same length")

    encoded = [_encode(c, s) for c, s in zip(cyc_types, sequences)]
    max_len = max(len(e) for e in encoded)

    ids_full = torch.full((n_seq, max_len), PAD_IDX, dtype=torch.long)
    mask_full = torch.zeros((n_seq, max_len), dtype=torch.long)
    owner, position = [], []
    for i, e in enumerate(encoded):
        ids_full[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        mask_full[i, : len(e)] = 1
        for p in range(2, len(e)):
            owner.append(i)
            position.append(p)
    owner = torch.tensor(owner, dtype=torch.long)
    position = torch.tensor(position, dtype=torch.long)

    totals = torch.zeros(n_seq, dtype=torch.float64)
    model.eval()
    for start in range(0, len(owner), batch_size):
        o = owner[start : start + batch_size]
        p = position[start : start + batch_size]
        rows = torch.arange(len(o))
        ids = ids_full[o].clone()
        true_ids = ids[rows, p].clone()
        ids[rows, p] = MASK_IDX

        logits = model(ids.to(device), mask_full[o].to(device))
        rows_d = rows.to(device)
        log_probs = F.log_softmax(logits[rows_d, p.to(device)].float(), dim=-1)
        picked = log_probs[rows_d, true_ids.to(device)].double().cpu()
        totals.index_add_(0, o, picked)

    lengths = np.array([len(e) - 2 for e in encoded], dtype=np.float64)
    pll = totals.numpy()
    return pll, pll / lengths
