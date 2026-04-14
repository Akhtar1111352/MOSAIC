"""
prepare_data.py
---------------
Download and organise the MOSAIC paper benchmarks into the expected
directory layout.

Supported datasets
------------------
  speechfake  : SpeechFake-MD (46 languages, multilingual SDD)
                https://github.com/YMLLG/SpeechFake
                → must be cloned manually (see instructions below)

  mlaad       : Multi-Language Audio Anti-Spoofing Dataset v8
                https://huggingface.co/datasets/mueller91/MLAAD
                → downloaded via HuggingFace datasets API

Expected output structure
-------------------------
  data/speechfake/
  ├── train/  (real/, fake/)
  ├── dev/    (real/, fake/)
  └── eval/   (real/, fake/)

  data/mlaad/
  └── eval/   (real/, fake/)

Usage
-----
  # SpeechFake-MD  (requires manual clone first — see note)
  python data/prepare_data.py --dataset speechfake --data_dir data/speechfake

  # MLAAD  (auto-downloaded via HuggingFace)
  python data/prepare_data.py --dataset mlaad --data_dir data/mlaad

Note on SpeechFake-MD
---------------------
SpeechFake-MD is distributed via GitHub:
  git clone https://github.com/YMLLG/SpeechFake

Follow their README to download the audio files (large-scale, ~tens of GB).
Once downloaded, point --raw_dir to the cloned repo root and this script
will organise the data into the expected structure.
"""

import argparse
import shutil
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_split_dirs(out_dir: Path):
    for split in ("train", "dev", "eval"):
        for label in ("real", "fake"):
            (out_dir / split / label).mkdir(parents=True, exist_ok=True)


def _infer_label(parts):
    for p in parts:
        lp = p.lower()
        if any(k in lp for k in ("genuine", "real", "bonafide", "bona")):
            return "real"
        if any(k in lp for k in ("spoof", "fake", "synth", "tts", "manip")):
            return "fake"
    return None


def _infer_split(parts):
    for p in parts:
        lp = p.lower()
        if "train" in lp:
            return "train"
        if "dev" in lp or "valid" in lp:
            return "dev"
        if "eval" in lp or "test" in lp:
            return "eval"
    return None


def _copy_stats(out_dir: Path):
    print("\n  Preparation complete.")
    for split in ("train", "dev", "eval"):
        for label in ("real", "fake"):
            d = out_dir / split / label
            if d.exists():
                n = len(list(d.glob("*.wav")))
                print(f"    {split}/{label:4s}: {n:>7,} files")
    print()


# ---------------------------------------------------------------------------
# SpeechFake-MD
# ---------------------------------------------------------------------------

def prepare_speechfake(raw_dir: Path, out_dir: Path):
    """
    Walk the raw SpeechFake clone and copy .wav files into
    {split}/real/ and {split}/fake/ directories.
    """
    if not raw_dir.exists():
        print(
            f"\n  ERROR: Raw directory not found: {raw_dir}\n"
            "  Please clone SpeechFake first:\n"
            "    git clone https://github.com/YMLLG/SpeechFake\n"
        )
        sys.exit(1)

    _make_split_dirs(out_dir)
    copied = 0
    for wav in raw_dir.rglob("*.wav"):
        parts = wav.parts
        split = _infer_split(parts)
        label = _infer_label(parts)
        if split and label:
            dest = out_dir / split / label / wav.name
            if not dest.exists():
                shutil.copy2(wav, dest)
                copied += 1

    print(f"  Copied {copied:,} files → {out_dir.resolve()}")
    _copy_stats(out_dir)


# ---------------------------------------------------------------------------
# MLAAD
# ---------------------------------------------------------------------------

def prepare_mlaad(out_dir: Path):
    """
    Download MLAAD v8 from HuggingFace and organise into eval/real/,
    eval/fake/ directories. MLAAD is used exclusively for OOD evaluation.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print(
            "  ERROR: 'datasets' package not installed.\n"
            "  Run: pip install datasets\n"
        )
        sys.exit(1)

    eval_real = out_dir / "eval" / "real"
    eval_fake = out_dir / "eval" / "fake"
    eval_real.mkdir(parents=True, exist_ok=True)
    eval_fake.mkdir(parents=True, exist_ok=True)

    print("  Loading MLAAD v8 from HuggingFace (this may take a while) ...")
    import torchaudio, torch

    ds = load_dataset("mueller91/MLAAD", split="test", trust_remote_code=True)

    for i, sample in enumerate(ds):
        audio  = sample["audio"]
        label  = "fake" if sample.get("label", 1) == 1 else "real"
        sr     = audio["sampling_rate"]
        wav_t  = torch.tensor(audio["array"]).float().unsqueeze(0)
        # Resample to 16 kHz
        if sr != 16000:
            wav_t = torchaudio.functional.resample(wav_t, sr, 16000)
        dest = (eval_fake if label == "fake" else eval_real) / f"mlaad_{i:07d}.wav"
        if not dest.exists():
            torchaudio.save(str(dest), wav_t, 16000)
        if (i + 1) % 5000 == 0:
            print(f"    Processed {i+1:,} samples ...")

    print(f"\n  MLAAD saved → {out_dir.resolve()}")
    _copy_stats(out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Prepare MOSAIC paper datasets")
    ap.add_argument("--dataset",  required=True,
                    choices=["speechfake", "mlaad"],
                    help="Which dataset to prepare.")
    ap.add_argument("--data_dir", required=True,
                    help="Output root directory.")
    ap.add_argument("--raw_dir",  default=None,
                    help="[SpeechFake only] Path to cloned SpeechFake repo.")
    args = ap.parse_args()

    out = Path(args.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "speechfake":
        raw = Path(args.raw_dir) if args.raw_dir else Path("SpeechFake")
        print(f"\nPreparing SpeechFake-MD  |  raw: {raw}  →  out: {out}")
        prepare_speechfake(raw, out)
    else:
        print(f"\nPreparing MLAAD v8  →  out: {out}")
        prepare_mlaad(out)


if __name__ == "__main__":
    main()
