"""Cechy RNNoise 0.2 @ 16 kHz: 24 pasma log (DCT) + 24 korelacje pitch (DCT) + okres.

FrameAnalyzer   — jedna ramka na raz, numpy (sesja na żywo, oracle).
FeatureBatchGPU — cały klip naraz na GPU (trening), te same wzory.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rnnoise2_dsp import (
    DCT,
    EBAND,
    FFT_DIV,
    FRAME_SIZE,
    FREQ_SIZE,
    GAIN_MASK_ENERGY,
    NB_BANDS,
    NB_FEATURES,
    PCM_SCALE,
    PITCH_BUF_SIZE,
    SILENCE_ENERGY,
    TRAIN_SILENCE_ENERGY,
    WINDOW_SIZE,
    BandOps,
    apply_window_np,
    band_corr_np,
    band_energy_np,
    estimate_pitch_period_np,
    estimate_pitch_period_torch,
    highpass_torch,
    log_spread_np,
)


def pitch_feature(period):
    """denoise.c: .01*(pitch_index-300) na 48 kHz. Okres 16 kHz ×3 = ta sama skala."""
    return 0.01 * (3.0 * period - 300.0)


class FrameAnalyzer:
    """rnn_compute_frame_features dla jednej ramki 160 próbek (już po HPF, skala int16)."""

    def __init__(self):
        self.analysis_mem = np.zeros(FRAME_SIZE)
        self.pitch_buf = np.zeros(PITCH_BUF_SIZE)

    def analysis(self, frame: np.ndarray):
        x = np.concatenate([self.analysis_mem, frame])
        self.analysis_mem = frame.copy()
        spec = np.fft.rfft(apply_window_np(x))
        return spec, band_energy_np(spec / FFT_DIV)

    def __call__(self, frame: np.ndarray) -> dict:
        frame = np.asarray(frame, dtype=np.float64)
        spec, ex = self.analysis(frame)
        self.pitch_buf = np.concatenate([self.pitch_buf[FRAME_SIZE:], frame])
        period = estimate_pitch_period_np(self.pitch_buf)
        start = PITCH_BUF_SIZE - WINDOW_SIZE - period
        pspec = np.fft.rfft(apply_window_np(self.pitch_buf[start:start + WINDOW_SIZE]))
        xs, ps = spec / FFT_DIV, pspec / FFT_DIV
        ep = band_energy_np(ps)
        exp = band_corr_np(xs, ps) / np.sqrt(0.001 + ex * ep)

        e = float(ex.sum())
        features = np.zeros(NB_FEATURES, dtype=np.float32)
        silence = e < SILENCE_ENERGY
        if not silence:
            features[:NB_BANDS] = log_spread_np(ex) @ DCT
            features[0] -= 12.0
            features[1] -= 4.0
            features[NB_BANDS:2 * NB_BANDS] = exp @ DCT
            features[2 * NB_BANDS] = pitch_feature(period)
        return {"features": features, "silence": silence, "X": spec, "P": pspec,
                "Ex": ex, "Ep": ep, "Exp": exp, "E": e}


class FeatureBatchGPU(nn.Module):
    """Cechy, cele gainów i maska dla całych klipów (B, L) — trening.

    Cele i maska jak dump_features.c (0.2):
      g = sqrt((Ey+1e-3)/(Ex+1e-3)) ≤ 1
      bez etykiety: E<0.1 (cisza), pasma nad lowpass, Ex i Ey < 5e-2
    """

    def __init__(self):
        super().__init__()
        self.ops = BandOps()
        self.register_buffer("eband", torch.tensor(EBAND[:NB_BANDS], dtype=torch.float32))

    def _frames(self, wav):
        return F.pad(wav, (FRAME_SIZE, 0)).unfold(-1, WINDOW_SIZE, FRAME_SIZE)

    def forward(self, mixed: torch.Tensor, clean: torch.Tensor,
                lowpass: torch.Tensor | None = None):
        """mixed, clean: (B, L) float [-1, 1]. lowpass: (B,) bin odcięcia albo None."""
        mixed = highpass_torch(mixed.float() * PCM_SCALE)
        clean = highpass_torch(clean.float() * PCM_SCALE)
        mf = self._frames(mixed)
        cf = self._frames(clean)
        b, t, _ = mf.shape
        ops = self.ops

        xs = torch.fft.rfft(ops.window(mf), dim=-1) / FFT_DIV
        ys = torch.fft.rfft(ops.window(cf), dim=-1) / FFT_DIV
        if lowpass is None:
            lowpass = torch.full((b,), FREQ_SIZE, device=mixed.device)
        lowpass = lowpass.to(mixed.device).float()
        keep = (torch.arange(FREQ_SIZE, device=mixed.device).float().view(1, 1, -1)
                < lowpass.view(-1, 1, 1)).float()
        xs = xs * keep
        ys = ys * keep
        ex = ops.energy(xs.real, xs.imag)
        ey = ops.energy(ys.real, ys.imag)

        bufs = F.pad(mixed, (PITCH_BUF_SIZE - FRAME_SIZE, 0)).unfold(-1, PITCH_BUF_SIZE, FRAME_SIZE)[:, :t]
        period = estimate_pitch_period_torch(bufs.reshape(-1, PITCH_BUF_SIZE)).view(b, t)
        start = (PITCH_BUF_SIZE - WINDOW_SIZE - period).long()
        idx = start.unsqueeze(-1) + torch.arange(WINDOW_SIZE, device=mixed.device)
        ps = torch.fft.rfft(ops.window(bufs.gather(2, idx)), dim=-1) / FFT_DIV
        ep = ops.energy(ps.real, ps.imag)
        exp = ops.corr(xs.real, xs.imag, ps.real, ps.imag) / torch.sqrt(0.001 + ex * ep)

        features = torch.empty(b, t, NB_FEATURES, device=mixed.device)
        ceps = ops.log_spread(ex) @ ops.dct
        ceps[..., 0] -= 12.0
        ceps[..., 1] -= 4.0
        features[..., :NB_BANDS] = ceps
        features[..., NB_BANDS:2 * NB_BANDS] = exp @ ops.dct
        features[..., 2 * NB_BANDS] = pitch_feature(period.float())

        target = torch.sqrt((ey + 1e-3) / (ex + 1e-3)).clamp(max=1.0)
        silence = ex.sum(-1) < TRAIN_SILENCE_ENERGY
        band_lp = (self.eband.view(1, -1) > lowpass.view(-1, 1)).float()
        band_lp = torch.where(band_lp.any(-1), band_lp.argmax(-1).float(),
                              torch.full_like(lowpass, float(NB_BANDS)))
        above = torch.arange(NB_BANDS, device=mixed.device).view(1, 1, -1) > band_lp.view(-1, 1, 1)
        quiet = (ey < GAIN_MASK_ENERGY) & (ex < GAIN_MASK_ENERGY)
        mask = ~(silence.unsqueeze(-1) | above | quiet)
        return features, target, mask.float(), silence
