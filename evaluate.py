"""
evaluate.py
-----------
Evaluate a MOSAIC checkpoint — in-domain (SpeechFake-MD) and
out-of-domain (MLAAD) — with optional t-SNE visualisation (Fig. 3).

Examples
--------
  # In-domain
  python evaluate.py --checkpoint checkpoints/mms_passt/best_model.pt \\
                     --data_dir data/speechfake --split eval

  # Out-of-domain (MLAAD)
  python evaluate.py --checkpoint checkpoints/mms_passt/best_model.pt \\
                     --data_dir data/mlaad --split eval

  # With t-SNE (reproduces Fig. 3c / 3d)
  python evaluate.py --checkpoint checkpoints/mms_passt/best_model.pt \\
                     --data_dir data/speechfake --split eval \\
                     --tsne --tsne_out results/tsne_mosaic_sf.png
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import SpeechFakeDataset, MLAADDataset
from models.mosaic import MOSAIC, BaselineFCN, BaselineCNN
from utils.metrics import compute_all_metrics, print_metrics


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["cfg"]
    mode = cfg.get("baseline_mode")
    if mode == "fcn":
        m = BaselineFCN(cfg["encoder1"])
    elif mode == "cnn":
        m = BaselineCNN(cfg["encoder1"])
    else:
        m = MOSAIC(
            encoder1=cfg["encoder1"], encoder2=cfg["encoder2"],
            token_dim=cfg.get("token_dim", 256),
            num_tokens=cfg.get("num_tokens", 16),
            curvature=cfg.get("curvature", 1.0),
            attn_heads=cfg.get("attn_heads", 4),
        )
    m.load_state_dict(ckpt["model_state"])
    return m.to(device).eval(), cfg


@torch.no_grad()
def extract(model, loader, device):
    feats, scores, labels = [], [], []
    is_mosaic = isinstance(model, MOSAIC)
    for wav, lbl in tqdm(loader, desc="  extracting", leave=False):
        wav = wav.to(device)
        if is_mosaic:
            x1, x2 = model._encode_and_tokenize(wav)
            z1h, z2h, z1s, z2s, z1e, z2e = model._geometry_views(x1, x2)
            Y = model.fusion(x1, x2, z1h, z2h, z1s, z2s, z1e, z2e)
            H = model.attention(Y)
            r = H.mean(dim=1)
            logits = model.classifier(r).squeeze(-1)
        else:
            logits = model(wav)
            r = torch.zeros(wav.shape[0], 1)
        feats.append(r.cpu().numpy())
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(lbl.numpy())
    return (np.concatenate(feats), np.concatenate(scores),
            np.concatenate(labels))


def plot_tsne(feats, labels, out_path, perplexity=30, title=""):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError:
        print("matplotlib / sklearn needed for t-SNE."); return
    print(f"  Running t-SNE on {feats.shape[0]} samples ...")
    emb = TSNE(n_components=2, perplexity=perplexity,
               random_state=42).fit_transform(feats)
    fig, ax = plt.subplots(figsize=(7, 6))
    for lid, (name, color) in enumerate(
        {0: ("Real", "#5BA15A"), 1: ("Fake", "#D65F5F")}.items()
    ):
        m = labels == lid
        ax.scatter(emb[m, 0], emb[m, 1], c=color, label=name,
                   s=6, alpha=0.6, rasterized=True)
    ax.legend(fontsize=12); ax.set_title(title or "t-SNE", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"  t-SNE saved → {out_path}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir",   required=True)
    ap.add_argument("--split",      default="eval", choices=["train","dev","eval"])
    ap.add_argument("--dataset",    default="speechfake", choices=["speechfake","mlaad"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--tsne",       action="store_true")
    ap.add_argument("--tsne_out",   default="results/tsne.png")
    ap.add_argument("--tsne_perplexity", type=int, default=30)
    ap.add_argument("--gpu",        type=int, default=0)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)

    DS = MLAADDataset if args.dataset == "mlaad" else SpeechFakeDataset
    ds = DS(Path(args.data_dir) / args.split, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    print(f"\nEvaluating on {args.dataset}/{args.split}  ({len(ds)} samples)")
    feats, scores, labels = extract(model, loader, device)
    metrics = compute_all_metrics(labels, scores)
    print("=" * 50)
    print_metrics(metrics, prefix=f"{args.dataset}/{args.split}")
    print("=" * 50)

    if args.tsne:
        enc = (f"{cfg.get('encoder1')}+{cfg.get('encoder2')}"
               if not cfg.get("baseline_mode") else cfg.get("encoder1"))
        plot_tsne(feats, labels, args.tsne_out,
                  args.tsne_perplexity, title=f"t-SNE [{enc}]")


if __name__ == "__main__":
    main()
