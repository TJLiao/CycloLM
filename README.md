# CycloLM
![CycloLM overview](assets/CycloLM_Scheme.png)

CycloLM is a masked language model for cyclic peptides. It is a Transformer encoder (33.5M parameters, hidden size 480, 12 layers, 8 heads) trained on CPSea with the input format `[CLS][MC|SS|IP] AA...`. MC, SS and IP denote main-chain (head-to-tail), disulfide-bond and isopeptide cyclization. Peptides of 5-16 residues are supported. For MC peptides the learned relative-position bias is circular, so scores and embeddings are invariant to rotation of the sequence.

## Layout

```
CycloLM/
  data/processed/         processed datasets (CPSea train/val, CPSea_PDB = Test 1, CPSet + CyclicPepedia = Test 2)
  script/train/           train.py
  script/example/         example scripts 01-08
  src/                    model.py, dataset.py, scoring.py
  weights/best_model.pt   pretrained checkpoint (not stored in git, see below)
```

## Installation

```bash
git clone https://github.com/tjliao/CycloLM.git
cd CycloLM
pip install -r requirements.txt
```

Python >= 3.9 and PyTorch >= 2.3 are required. A GPU is optional; every example runs on CPU.

## Pretrained weights

Download `best_model.pt` from Zenodo (https://doi.org/10.5281/zenodo.25275237) and place it at `weights/best_model.pt`.

## Examples

Every script has a `CONFIG` dictionary at the top. Paths are derived from the location of the script, so the scripts run from any working directory. Edit `CONFIG` to change inputs, targets or sampling settings. Outputs are written to `script/example/runs/`.

```bash
cd script/example
python 01_score_pll.py
```

<table>
  <tr>
    <th width="25%">Script</th>
    <th width="50%">Purpose</th>
    <th width="25%">Main output</th>
  </tr>
  <tr>
    <td><code>01_score_pll.py</code></td>
    <td>Pseudo-log-likelihood (PLL) of sequences in Test 1 and Test 2</td>
    <td><code>runs/pll/pll_&lt;dataset&gt;.tsv</code></td>
  </tr>
  <tr>
    <td><code>02_extract_embeddings.py</code></td>
    <td>Mean-pooled 480-d sequence embeddings, with the true type and with MC/SS/IP forced</td>
    <td><code>runs/embeddings/*.npy</code></td>
  </tr>
  <tr>
    <td><code>03_generate_sequences.py</code></td>
    <td>Unconditional iterative generation, 100 sequences per length (5-16) for MC, SS and IP</td>
    <td><code>runs/generation/*.tsv</code></td>
  </tr>
  <tr>
    <td><code>04_generate_fixed_core.py</code></td>
    <td>Linker generation around a fixed core (default ACDEF, MC, length 10)</td>
    <td><code>runs/fixed_core_ACDEF/linker_sequences.tsv</code></td>
  </tr>
  <tr>
    <td><code>05_optimize_icm.py</code></td>
    <td>Greedy iterated conditional modes (ICM) optimization of free positions, 2000 seeds</td>
    <td><code>runs/icm/*_icm_candidates.tsv</code></td>
  </tr>
  <tr>
    <td><code>06_optimize_icm_random_start.py</code></td>
    <td>ICM from random starting points (INIT_MODE = sample or uniform) to reach more local optima</td>
    <td><code>runs/icm_random_start/*.tsv</code></td>
  </tr>
  <tr>
    <td><code>07_generate_single_pass.py</code></td>
    <td>Single-pass generation: all positions predicted in one forward pass and sampled independently</td>
    <td><code>runs/generation_single_pass/*.tsv</code></td>
  </tr>
  <tr>
    <td><code>08_optimize_single_pass.py</code></td>
    <td>Single-pass optimization of free positions (argmax at TEMPERATURE 0, sampling above 0)</td>
    <td><code>runs/single_pass/*.tsv</code></td>
  </tr>
</table>

All output tables include `pll` and `pll_per_aa`.

Default optimization targets in 05, 06 and 08:

- HIV integrase (PDB 3AVB), MC: `DNLDSLKI`, free positions `[2, 3, 4, 5]` (a rotation of `SLKIDNLD` with free positions 0, 1, 6, 7).
- upain-1 (PDB 2NWN), SS: `CSWRGLENHRMC`, free positions `[1, 5, 9, 10]`.

Positions are 0-based.

### Definitions

- **PLL**: each position is masked once, the log-probability of the true residue is taken from the full-vocabulary log-softmax, and the values are summed. `pll_per_aa` is PLL divided by sequence length.
- **Iterative generation** (03, 04): positions are filled one at a time in random order, sampling among the 20 canonical amino acids.
- **ICM** (05, 06): one free position at a time is masked and replaced by the argmax of the conditional distribution given the rest of the sequence, until no free position changes. The seed determines the visiting order (and the starting point in 06 and in 05 when `T_START` > 0).
- **Single-pass** (07, 08): all target positions are masked together and predicted in a single forward pass, then treated as independent.

### Using the model in your own code

```python
import sys, torch
sys.path.insert(0, "src")
from model import CycloLM
from scoring import compute_pll
```

```python
model = CycloLM(model_size="small")
model.load_state_dict(torch.load("weights/best_model.pt", map_location="cpu"))
model.eval()
pll, pll_per_aa = compute_pll(model, "MC", ["DNLDSLKI"], device="cpu")
```

`cyc_types` may be a single string or a list with one entry per sequence.

## Training

```bash
cd script/train
python train.py
```

Edit `CONFIG` in `train.py` for paths and hyperparameters. Defaults: warmup-stable-decay schedule (5 / 120 / 150 epochs), AdamW (weight decay 0.01), batch size 512, gradient clipping 1.0, seed 42. `data/processed/CPSea/cpsea_train.tsv.gz` is read directly (gzip is inferred from the extension). Training logs and `model_config.json` are written to `script/train/runs/`.

## Data

See `data/processed/`. Test 1 is CPSea_PDB, Test 2 is the merged CPSet + CyclicPepedia set.

## Citation

If you use CycloLM, please cite the accompanying manuscript (details to be added upon publication).

## License

This project is released under the MIT License (see `LICENSE`).
