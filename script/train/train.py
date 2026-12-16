from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from model import CycloLM, VOCAB
from dataset import CPSeaDataset, collate_batch


CONFIG = {
    "train":      str(REPO_ROOT / "data" / "processed" / "CPSea" / "cpsea_train.tsv.gz"),
    "val":        str(REPO_ROOT / "data" / "processed" / "CPSea" / "cpsea_val.tsv"),
    "out":        str(Path(__file__).resolve().parent / "runs" / "{model_size}_warmup-stable-decay"),
    "resume":     True,
    "debug_size": None,

    "model_size": "small",
    "dropout":    0.1,

    "epochs":          150,
    "batch_size":      512,
    "eval_batch_size": 512,
    "weight_decay":    0.01,
    "grad_clip":       1.0,

    "lr":             1e-4,
    "lr_start":       1e-5,
    "lr_min":         1e-6,
    "warmup_epochs":  5,
    "stable_epochs":  120,

    "mixed_precision": True,
    "compile":         False,

    "num_workers": 4,
    "device":      "cuda",
    "seed":        42,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(
    model, loader, optimizer, scaler,
    device, grad_clip, epoch, use_amp,
) -> float:
    model.train()
    total_loss = total_toks = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} train",
                leave=False, unit="batch", dynamic_ncols=True)

    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attn_mask)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        n = (labels != -100).sum().item()
        total_loss += loss.item() * n
        total_toks += n
        pbar.set_postfix(loss=f"{total_loss / max(1, total_toks):.4f}")

    return total_loss / max(1, total_toks)


@torch.no_grad()
def eval_epoch(
    model, loader, device, desc="eval", use_amp=False,
) -> dict:
    model.eval()
    total_loss    = total_toks = 0
    total_correct = 0

    for batch in tqdm(loader, desc=desc, leave=False,
                      unit="batch", dynamic_ncols=True):
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        with autocast("cuda", enabled=use_amp):
            logits = model(input_ids, attn_mask)
            loss   = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )

        n = (labels != -100).sum().item()
        total_loss += loss.item() * n
        total_toks += n

        preds   = logits.argmax(dim=-1)
        mask    = labels != -100
        total_correct += (preds[mask] == labels[mask]).sum().item()

    avg_loss = total_loss / max(1, total_toks)
    accuracy = total_correct / max(1, total_toks)
    return {
        "loss":     avg_loss,
        "ppl":      math.exp(avg_loss),
        "accuracy": accuracy,
    }


def main():
    cfg = CONFIG
    set_seed(cfg["seed"])

    out_dir = Path(cfg["out"].format(model_size=cfg["model_size"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    device  = torch.device(cfg["device"])
    use_amp = cfg["mixed_precision"] and device.type == "cuda"
    print(f"Device: {device}  |  AMP: {use_amp}  |  compile: {cfg['compile']}")


    print(f"\n[Data] Loading training set: {cfg['train']}")
    train_dataset = CPSeaDataset(cfg["train"])

    print(f"[Data] Loading validation set: {cfg['val']}")
    val_dataset = CPSeaDataset(cfg["val"], fixed_seed=cfg["seed"])

    if cfg["debug_size"] is not None:
        from torch.utils.data import Subset
        train_dataset = Subset(train_dataset, range(cfg["debug_size"]))
        val_dataset   = Subset(val_dataset,   range(max(1, cfg["debug_size"] // 4)))
        print(f"[Data] Debug mode: train={len(train_dataset):,}, val={len(val_dataset):,}")

    dl_train = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_batch,
    )
    dl_val = DataLoader(
        val_dataset,
        batch_size=cfg["eval_batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_batch,
    )

    print(f"[Data] train batches: {len(dl_train):,}  |  val batches: {len(dl_val):,}")


    model = CycloLM(model_size=cfg["model_size"], dropout=cfg["dropout"]).to(device)

    if cfg["compile"]:
        print("[Model] torch.compile (the first epoch will be slower)")
        model = torch.compile(model)

    n_params = model.count_parameters()
    print(f"[Model] {cfg['model_size']}  |  Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    with open(out_dir / "model_config.json", "w") as f:
        json.dump({"model_size": cfg["model_size"], "train_config": cfg}, f, indent=2)


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr_start"],
        weight_decay=cfg["weight_decay"],
    )
    scaler = GradScaler("cuda", enabled=use_amp)


    best_val_loss = float("inf")
    history       = []
    start_epoch   = 1
    hist_path     = out_dir / "history.jsonl"
    resume_path   = out_dir / "resume.pt"

    if cfg["resume"] and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        best_val_loss = ckpt["best_val_loss"]
        start_epoch   = ckpt["epoch"] + 1
        if hist_path.exists():
            with open(hist_path) as f:
                history = [r for r in map(json.loads, f) if r["epoch"] <= ckpt["epoch"]]
        with open(hist_path, "w") as f:
            for r in history:
                f.write(json.dumps(r) + "\n")
        print(f"[Resume] from epoch {ckpt['epoch']}  best_val_loss={best_val_loss:.6f}")
    elif hist_path.exists():
        hist_path.unlink()

    decay_epochs = cfg["epochs"] - cfg["stable_epochs"]

    print(f"\n[Train] Starting training for {cfg['epochs']} epochs\n"
          f"[Train] WSD schedule: warmup 1-{cfg['warmup_epochs']}, "
          f"stable {cfg['warmup_epochs']+1}-{cfg['stable_epochs']} (lr={cfg['lr']:.0e}), "
          f"decay {cfg['stable_epochs']+1}-{cfg['epochs']} (cosine -> {cfg['lr_min']:.0e})\n")

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.time()
        set_seed(cfg["seed"] + epoch)

        if epoch <= cfg["warmup_epochs"]:
            new_lr = (
                cfg["lr_start"]
                + (cfg["lr"] - cfg["lr_start"]) * epoch / cfg["warmup_epochs"]
            )
        elif epoch <= cfg["stable_epochs"]:
            new_lr = cfg["lr"]
        else:
            progress = (epoch - cfg["stable_epochs"]) / decay_epochs
            new_lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (
                1 + math.cos(math.pi * progress)
            )

        for pg in optimizer.param_groups:
            pg["lr"] = new_lr

        train_loss = train_epoch(
            model, dl_train, optimizer, scaler,
            device, cfg["grad_clip"], epoch, use_amp,
        )

        val_metrics = eval_epoch(
            model, dl_val, device,
            desc=f"Epoch {epoch} val", use_amp=use_amp,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed    = time.time() - t0

        row = {
            "epoch":      epoch,
            "train_loss": round(train_loss,              6),
            "val_loss":   round(val_metrics["loss"],     6),
            "val_ppl":    round(val_metrics["ppl"],      4),
            "val_acc":    round(val_metrics["accuracy"], 4),
            "lr":         round(current_lr,              8),
            "elapsed_s":  round(elapsed,                 1),
        }
        print(json.dumps(row))
        history.append(row)
        with open(hist_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        torch.save(model.state_dict(), out_dir / "last_model.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"  best model saved (val_loss={best_val_loss:.6f})")

        tmp = out_dir / "resume.pt.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "best_val_loss": best_val_loss,
                    "epoch": epoch}, tmp)
        os.replace(tmp, resume_path)

    if not history:
        print("[Done] Nothing to train (already finished).")
        return
    best_row = min(history, key=lambda r: r["val_loss"])
    print(f"\n[Done] Best epoch={best_row['epoch']}  "
          f"val_loss={best_row['val_loss']}  "
          f"val_ppl={best_row['val_ppl']}  "
          f"val_acc={best_row['val_acc']}")
    print(f"[Done] Outputs -> {out_dir}/")


if __name__ == "__main__":
    main()
