"""
data/dataset.py
---------------
PyTorch Dataset classes for the MOSAIC paper benchmarks.

SpeechFakeDataset : SpeechFake-MD multilingual benchmark
  - 46 languages, 16 kHz mono
  - Train on EN + ZH; evaluate across all 46 languages
  - Source: https://github.com/YMLLG/SpeechFake

MLAADDataset      : Multi-Language Audio Anti-Spoofing Dataset (v8)
  - 570.3 h of synthetic speech, 40 languages, 119 TTS systems
  - Used exclusively for out-of-domain (cross-dataset) evaluation
  - Source: https://huggingface.co/datasets/mueller91/MLAAD

Both datasets share the same directory structure:
  {root}/
  ├── train/  (real/, fake/)   ← SpeechFake-MD only
  ├── dev/    (real/, fake/)   ← SpeechFake-MD only
  └── eval/   (real/, fake/)

Labels: 0 = real (bona fide), 1 = fake (synthetic / manipulated)
"""

import random
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
import torchaudio


class _AudioDataset(Dataset):
    """Shared base for both benchmark datasets."""

    LABEL_MAP = {"real": 0, "fake": 1}

    def __init__(
        self,
        root_dir: str,
        max_duration: float = 4.0,
        sample_rate: int = 16000,
        augment: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.root = Path(root_dir)
        self.max_samples = int(max_duration * sample_rate)
        self.sr = sample_rate
        self.augment = augment
        random.seed(seed)

        self.samples: List[Tuple[Path, int]] = []
        self._load()

    def _load(self):
        for label_name, label_id in self.LABEL_MAP.items():
            d = self.root / label_name
            if not d.exists():
                raise FileNotFoundError(
                    f"Expected directory not found: {d}\n"
                    "Run `python data/prepare_data.py` first."
                )
            for p in sorted(d.glob("*.wav")):
                self.samples.append((p, label_id))
        if not self.samples:
            raise RuntimeError(f"No .wav files found under {self.root}")

    def _load_audio(self, path: Path) -> torch.Tensor:
        wav, sr = torchaudio.load(str(path))
        if sr != self.sr:
            wav = torchaudio.functional.resample(wav, sr, self.sr)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        wav = wav.squeeze(0)   # (T,)
        T = wav.shape[0]
        if T >= self.max_samples:
            start = random.randint(0, T - self.max_samples) if self.augment \
                    else (T - self.max_samples) // 2
            wav = wav[start: start + self.max_samples]
        else:
            wav = torch.nn.functional.pad(wav, (0, self.max_samples - T))
        return wav

    def _augment(self, wav: torch.Tensor) -> torch.Tensor:
        gain  = 10 ** (random.uniform(-0.5, 0.5) / 20.0)
        noise = torch.randn_like(wav) * wav.std() * 0.03
        return (wav * gain + noise).clamp(-1.0, 1.0)

    def get_labels(self) -> List[int]:
        return [l for _, l in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        wav = self._load_audio(path)
        if self.augment:
            wav = self._augment(wav)
        return wav, label


class SpeechFakeDataset(_AudioDataset):
    """
    SpeechFake-MD multilingual SDD benchmark.
    Training restricted to English + Chinese; evaluation over 46 languages.
    """

    def __repr__(self):
        n_r = sum(1 for _, l in self.samples if l == 0)
        n_f = sum(1 for _, l in self.samples if l == 1)
        return f"SpeechFakeDataset(root={self.root}, real={n_r}, fake={n_f})"


class MLAADDataset(_AudioDataset):
    """
    MLAAD v8 — out-of-domain evaluation only.
    570.3 h, 40 languages, 119 TTS models, 58 architectures.
    """

    def __repr__(self):
        n_r = sum(1 for _, l in self.samples if l == 0)
        n_f = sum(1 for _, l in self.samples if l == 1)
        return f"MLAADDataset(root={self.root}, real={n_r}, fake={n_f})"
