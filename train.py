"""
train.py
--------
Training script for MOSAIC (and FCN/CNN baselines) on SpeechFake-MD.

Usage
-----
  # MOSAIC with MMS + PaSST (paper's best config)
  python train.py --config configs/mosaic.yaml

  # Custom encoder pair
  python train.py --encoder1 xlsr --encoder2 passt --output_dir checkpoints/xlsr_passt

  # Single-encoder baseline
  python train.py --encoder1 passt --baseline_mode cnn

Available encoders: whisper | xlsr | mms | wavlm | wav2vec2 | xvector | passt
"""

import argparse, os, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from data.dataset import SpeechFakeDataset
from models.mosaic import MOSAIC, BaselineFCN, BaselineCNN
from utils.metrics import compute_all_metrics, print_metrics


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg, device):
    mode = cfg.get("baseline_mode")
    if mode == "fcn":
        m = BaselineFCN(cfg["encoder1"],
                        dropout=cfg.get("dropout", 0.3))
    elif mode == "cnn":
        m = BaselineCNN(cfg["encoder1"],
                        dropout=cfg.get("dropout", 0.3))
    else:
        m = MOSAIC(
            encoder1=cfg["encoder1"],
            encoder2=cfg["encoder2"],
            token_dim=cfg.get("token_dim", 256),
            num_tokens=cfg.get("num_tokens", 16),
            curvature=cfg.get("curvature", 1.0),
            attn_heads=cfg.get("attn_heads", 4),
            attn_dropout=cfg.get("attn_dropout", 0.1),
            fcn_hidden1=cfg.get("fcn_hidden1", 90),
            fcn_hidden2=cfg.get("fcn_hidden2", 45),
            dropout=cfg.get("dropout", 0.3),
        )
    return m.to(device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores, labels = [], []
    for wav, lbl in tqdm(loader, desc="  eval", leave=False):
        wav = wav.to(device)
        logits = model(wav)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(lbl.numpy())
    return compute_all_metrics(
        np.concatenate(labels), np.concatenate(scores)
    )


def train_epoch(model, loader, optim, device):
    model.train()
    total = 0.0
    for wav, lbl in tqdm(loader, desc="  train", leave=False):
        wav, lbl = wav.to(device), lbl.to(device)
        optim.zero_grad()
        if isinstance(model, MOSAIC):
            loss = model.compute_loss(wav, lbl)
        else:
            logits = model(wav)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, lbl.float()
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        total += loss.item()
    return total / len(loader)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",       default="configs/mosaic.yaml")
    ap.add_argument("--encoder1",     default=None)
    ap.add_argument("--encoder2",     default=None)
    ap.add_argument("--baseline_mode",default=None)
    ap.add_argument("--data_dir",     default=None)
    ap.add_argument("--output_dir",   default=None)
    ap.add_argument("--epochs",       type=int, default=None)
    ap.add_argument("--batch_size",   type=int, default=None)
    ap.add_argument("--lr",           type=float, default=None)
    ap.add_argument("--seed",         type=int, default=None)
    ap.add_argument("--gpu",          type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    for k in ["encoder1","encoder2","baseline_mode","data_dir",
              "output_dir","epochs","batch_size","lr","seed"]:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v

    set_seed(cfg.get("seed", 42))
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.get("output_dir", "checkpoints")); out.mkdir(parents=True, exist_ok=True)

    print(f"\nDevice : {device}")
    print(f"Model  : {cfg.get('baseline_mode', 'mosaic')}")
    print(f"Enc 1  : {cfg['encoder1']}")
    if not cfg.get("baseline_mode"):
        print(f"Enc 2  : {cfg['encoder2']}")

    data_dir = Path(cfg["data_dir"])
    train_ds = SpeechFakeDataset(data_dir/"train", augment=True,  seed=cfg.get("seed",42))
    dev_ds   = SpeechFakeDataset(data_dir/"dev",   augment=False, seed=cfg.get("seed",42))
    bs = cfg.get("batch_size", 32)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=4, pin_memory=True)
    dev_loader   = DataLoader(dev_ds,   batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    model  = build_model(cfg, device)
    optim  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(cfg.get("lr", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    sched   = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, "min", factor=0.5, patience=5)
    epochs  = cfg.get("epochs", 50)
    patience = cfg.get("early_stopping_patience", 10)
    best_eer, no_improve = float("inf"), 0
    ckpt = out / "best_model.pt"

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optim, device)
        m    = evaluate(model, dev_loader, device)
        sched.step(m["eer"])
        print(f"Epoch {epoch:3d}/{epochs}  loss={loss:.4f}  ", end="")
        print_metrics(m, prefix="dev")

        if m["eer"] < best_eer:
            best_eer = m["eer"]; no_improve = 0
            torch.save({"model_state": model.state_dict(), "cfg": cfg,
                        "epoch": epoch, "eer": best_eer}, ckpt)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}."); break

    print(f"\nBest dev EER: {best_eer:.2f}%  (checkpoint: {ckpt})")


if __name__ == "__main__":
    main()
