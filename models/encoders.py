"""
encoders.py
-----------
Frozen pretrained speech/audio encoder wrappers for MOSAIC.

Supported encoders (Section III-A of paper)
--------------------------------------------
  whisper   : Whisper-base  (OpenAI) — multilingual encoder-decoder
  xlsr      : XLS-R 300M   (Facebook) — cross-lingual self-supervised
  mms       : MMS-1B        (Facebook) — massively multilingual (1000+ langs)
  wavlm     : WavLM-base   (Microsoft) — masked speech + denoising SSL
  wav2vec2  : Wav2Vec 2.0 base (Facebook) — contrastive SSL
  xvector   : X-vector      (SpeechBrain / VoxCeleb) — speaker DNN
  passt     : PaSST         (Koutini et al.) — patch-based audio spectrogram

All encoders: frozen during training (requires_grad = False).
All return frame-level features (B, T, D) for downstream tokenization.
Audio resampled to 16 kHz (as specified in paper Sec. III-A).
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class BaseEncoder(nn.Module, ABC):
    """Abstract base for all frozen pretrained encoders."""

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform : (B, T_samples)  16 kHz mono audio
        Returns:
            features : (B, T_frames, D)  frame-level features
        """
        ...

    def freeze(self):
        for p in self.parameters():
            p.requires_grad_(False)
        return self


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------

class WhisperEncoder(BaseEncoder):
    """
    Whisper-base: multilingual encoder–decoder Transformer trained on
    680k hours of labeled internet speech–text pairs.
    HF: openai/whisper-base  |  output_dim: 512
    """

    def __init__(self):
        super().__init__()
        from transformers import WhisperModel, WhisperFeatureExtractor
        self.model = WhisperModel.from_pretrained("openai/whisper-base")
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
            "openai/whisper-base"
        )
        self.output_dim = 512
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        device = waveform.device
        inputs = self.feature_extractor(
            waveform.cpu().numpy(),
            return_tensors="pt",
            sampling_rate=16000,
        )
        feats = inputs["input_features"].to(device)
        return self.model.encoder(feats).last_hidden_state   # (B, T, 512)


# ---------------------------------------------------------------------------
# XLS-R
# ---------------------------------------------------------------------------

class XLSREncoder(BaseEncoder):
    """
    XLS-R 300M: large-scale multilingual self-supervised speech model.
    Trained on 436k hours of unlabeled speech across 128 languages.
    HF: facebook/wav2vec2-xls-r-300m  |  output_dim: 1024
    """

    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.model = Wav2Vec2Model.from_pretrained(
            "facebook/wav2vec2-xls-r-300m"
        )
        self.output_dim = 1024
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.model(waveform).last_hidden_state   # (B, T, 1024)


# ---------------------------------------------------------------------------
# MMS
# ---------------------------------------------------------------------------

class MMSEncoder(BaseEncoder):
    """
    MMS (Massively Multilingual Speech) 1B: trained on unlabeled audio
    across 1000+ languages. Strong zero-shot cross-lingual transfer.
    HF: facebook/mms-1b  |  output_dim: 1280
    """

    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.model = Wav2Vec2Model.from_pretrained("facebook/mms-1b")
        self.output_dim = 1280
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.model(waveform).last_hidden_state   # (B, T, 1280)


# ---------------------------------------------------------------------------
# WavLM
# ---------------------------------------------------------------------------

class WavLMEncoder(BaseEncoder):
    """
    WavLM-base: masked speech modeling with denoising objective.
    Predicts clean pseudo-labels on masked + noise-perturbed regions.
    HF: microsoft/wavlm-base  |  output_dim: 768
    """

    def __init__(self):
        super().__init__()
        from transformers import WavLMModel
        self.model = WavLMModel.from_pretrained("microsoft/wavlm-base")
        self.output_dim = 768
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.model(waveform).last_hidden_state   # (B, T, 768)


# ---------------------------------------------------------------------------
# Wav2Vec 2.0
# ---------------------------------------------------------------------------

class Wav2Vec2Encoder(BaseEncoder):
    """
    Wav2Vec 2.0 base: contrastive self-supervised learning over masked
    latent speech features. Convolutional encoder + Transformer context net.
    HF: facebook/wav2vec2-base  |  output_dim: 768
    """

    def __init__(self):
        super().__init__()
        from transformers import Wav2Vec2Model
        self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        self.output_dim = 768
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.model(waveform).last_hidden_state   # (B, T, 768)


# ---------------------------------------------------------------------------
# X-vector
# ---------------------------------------------------------------------------

class XVectorEncoder(BaseEncoder):
    """
    X-vector: DNN speaker embedding with statistics pooling,
    trained with speaker classification on VoxCeleb.
    HF: speechbrain/spkrec-xvect-voxceleb  |  output_dim: 512
    Returns (B, 1, 512) — single utterance-level token.
    """

    def __init__(self):
        super().__init__()
        from speechbrain.pretrained import EncoderClassifier
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            run_opts={"device": "cpu"},
        )
        self.output_dim = 512
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.model.encode_batch(waveform)   # (B, 1, 512)


# ---------------------------------------------------------------------------
# PaSST
# ---------------------------------------------------------------------------

class PaSSTEncoder(BaseEncoder):
    """
    PaSST: Patchout faSt Spectrogram Transformer for audio tagging.
    Operates on overlapping time–frequency patches with Patchout regularization.
    Disentangled time/frequency positional encodings for variable-length audio.
    https://github.com/kkoutini/PaSST  |  output_dim: 768
    """

    def __init__(self):
        super().__init__()
        try:
            from passt.model import get_model
        except ImportError:
            raise ImportError(
                "PaSST not found. Install with:\n"
                "  pip install git+https://github.com/kkoutini/PaSST"
            )
        self.model = get_model(
            arch="passt_s_swa_p16_128_ap476",
            pretrained=True,
            n_classes=527,
            in_channels=1,
            fstride=10,
            tstride=10,
        )
        self.output_dim = 768
        self.freeze()

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        import torchaudio.transforms as T
        mel = T.MelSpectrogram(sample_rate=16000, n_mels=128)(waveform)
        mel = (mel + 1e-7).log().unsqueeze(1)
        tokens = self.model.patch_embed(mel)
        tokens = self.model.blocks(tokens)
        return tokens   # (B, N_patches, 768)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_REGISTRY = {
    "whisper":  WhisperEncoder,
    "xlsr":     XLSREncoder,
    "mms":      MMSEncoder,
    "wavlm":    WavLMEncoder,
    "wav2vec2": Wav2Vec2Encoder,
    "xvector":  XVectorEncoder,
    "passt":    PaSSTEncoder,
}


def get_encoder(name: str) -> BaseEncoder:
    """
    Factory — returns a frozen pretrained encoder by name.

    Args:
        name : one of ['whisper', 'xlsr', 'mms', 'wavlm',
                       'wav2vec2', 'xvector', 'passt']
    """
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown encoder '{name}'. Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]()
