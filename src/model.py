import torch
import torch.nn as nn
import torch.nn.functional as F


AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

SPECIAL_TOKENS = ["[PAD]", "[MASK]", "[CLS]"]
CYCLIC_TOKENS  = ["[MC]", "[SS]", "[IP]"]

ALL_TOKENS = AMINO_ACIDS + SPECIAL_TOKENS + CYCLIC_TOKENS

VOCAB = {token: idx for idx, token in enumerate(ALL_TOKENS)}
assert len(VOCAB) == 26, f"Vocab size should be 26, got {len(VOCAB)}"

PAD_IDX  = VOCAB["[PAD]"]
MASK_IDX = VOCAB["[MASK]"]
CLS_IDX  = VOCAB["[CLS]"]
MC_IDX   = VOCAB["[MC]"]

CYCLIC_IDXS = {VOCAB["[MC]"], VOCAB["[SS]"], VOCAB["[IP]"]}
assert [VOCAB["[MC]"], VOCAB["[SS]"], VOCAB["[IP]"]] == [MC_IDX, MC_IDX + 1, MC_IDX + 2]

MIN_AA = 5
MAX_AA = 16

MAX_REL_DIST = 16


MODEL_CONFIGS = {
    "small": {
        "hidden_dim":  480,
        "num_layers":  12,
        "num_heads":   8,
        "ffn_dim":     1920,
    },
}


class RelativePositionBias(nn.Module):

    def __init__(self, num_heads: int, max_rel_dist: int = MAX_REL_DIST):
        super().__init__()
        self.max_rel_dist = max_rel_dist
        self.table_size = 2 * max_rel_dist + 1
        self.table = nn.Embedding(3 * self.table_size, num_heads)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape
        device = input_ids.device
        R = self.max_rel_dist

        valid = attention_mask.bool()
        n_aa = (valid.sum(dim=1) - 2).clamp(min=1)
        pos = torch.arange(L, device=device) - 2
        is_aa = (pos >= 0).unsqueeze(0) & valid

        d = (pos.view(1, 1, L) - pos.view(1, L, 1)).expand(B, L, L)

        n = n_aa.view(B, 1, 1)
        dm = torch.remainder(d, n)
        dm = torch.where(dm > n // 2, dm - n, dm)

        type_idx = (input_ids[:, 1] - MC_IDX).clamp(0, 2)
        is_mc = (type_idx == 0).view(B, 1, 1)
        rel = torch.where(is_mc, dm, d).clamp(-R, R) + R
        idx = rel + type_idx.view(B, 1, 1) * self.table_size

        bias = self.table(idx)
        pair_ok = is_aa.unsqueeze(2) & is_aa.unsqueeze(1)
        bias = bias * pair_ok.unsqueeze(-1)
        return bias.permute(0, 3, 1, 2)


class EncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, ffn_dim: int, dropout: float):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.dropout_p = dropout

        self.ln1  = nn.LayerNorm(hidden_dim)
        self.qkv  = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.ln2  = nn.LayerNorm(hidden_dim)
        self.ff1  = nn.Linear(hidden_dim, ffn_dim)
        self.ff2  = nn.Linear(ffn_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).view(B, L, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.proj(a))
        x = x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ln2(x))))))
        return x


class CycloLM(nn.Module):

    def __init__(self, model_size: str = "small", dropout: float = 0.1):
        super().__init__()

        assert model_size in MODEL_CONFIGS, \
            f"model_size must be 'small', got '{model_size}'"

        cfg = MODEL_CONFIGS[model_size]
        self.hidden_dim = cfg["hidden_dim"]
        self.model_size = model_size

        vocab_size = len(VOCAB)

        self.token_embedding = nn.Embedding(
            vocab_size, self.hidden_dim, padding_idx=PAD_IDX
        )
        self.emb_dropout = nn.Dropout(dropout)

        self.rel_bias = RelativePositionBias(cfg["num_heads"])

        self.layers = nn.ModuleList([
            EncoderLayer(self.hidden_dim, cfg["num_heads"], cfg["ffn_dim"], dropout)
            for _ in range(cfg["num_layers"])
        ])

        self.mlm_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, vocab_size),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bias = self.rel_bias(input_ids, attention_mask)
        key_ok = attention_mask.bool().view(input_ids.size(0), 1, 1, -1)
        bias = bias.masked_fill(~key_ok, float("-inf"))

        x = self.emb_dropout(self.token_embedding(input_ids))
        for layer in self.layers:
            x = layer(x, bias)
        return x

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.mlm_head(self._encode(input_ids, attention_mask))

    def get_representations(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self._encode(input_ids, attention_mask)

        non_aa_ids = {PAD_IDX, MASK_IDX, CLS_IDX} | CYCLIC_IDXS
        aa_mask = torch.ones_like(input_ids, dtype=torch.bool)
        for idx in non_aa_ids:
            aa_mask &= (input_ids != idx)

        aa_mask_float = aa_mask.unsqueeze(-1).to(x.dtype)
        sum_repr = (x * aa_mask_float).sum(dim=1)
        count    = aa_mask_float.sum(dim=1).clamp(min=1e-9)
        return sum_repr / count

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)

    def make(cyc, seq_ids, L):
        ids = [CLS_IDX, VOCAB[cyc]] + seq_ids
        mask = [1] * len(ids) + [0] * (L - len(ids))
        ids = ids + [PAD_IDX] * (L - len(ids))
        return torch.tensor(ids), torch.tensor(mask)

    m = CycloLM(model_size="small")
    print(f"[small] Parameters: {m.count_parameters():,} ({m.count_parameters()/1e6:.1f}M)")

    model = CycloLM(model_size="small").eval()
    nn.init.normal_(model.rel_bias.table.weight, std=1.0)

    seq = [VOCAB[a] for a in "ARLKPGWQDE"]
    n = len(seq)
    k = 3
    rot = seq[k:] + seq[:k]
    for cyc in ["[MC]", "[SS]", "[IP]"]:
        a_ids, a_mask = make(cyc, seq, 18)
        b_ids, b_mask = make(cyc, rot, 18)
        with torch.no_grad():
            la = model(a_ids[None], a_mask[None])[0]
            lb = model(b_ids[None], b_mask[None])[0]
        perm = [2 + ((p + k) % n) for p in range(n)]
        diff = (lb[2:2 + n] - la[perm]).abs().max().item()
        expected = "invariant (expected)" if cyc == "[MC]" else "differs (expected)"
        print(f"  {cyc}: max |logits(rotated) - rotate(logits)| = {diff:.2e}  -> {expected}")

    ids1, m1 = make("[MC]", seq, 12)
    ids2, m2 = make("[MC]", seq, 18)
    with torch.no_grad():
        l1 = model(ids1[None], m1[None])[0, :12]
        l2 = model(ids2[None], m2[None])[0, :12]
    print(f"  padding independence: max diff = {(l1 - l2).abs().max().item():.2e} (expect ~1e-6)")

    reprs = model.get_representations(ids2[None], m2[None])
    print(f"  repr shape: {tuple(reprs.shape)}")
