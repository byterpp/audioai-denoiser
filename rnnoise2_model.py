"""RNNoise 0.2 @ 16 kHz — sieć (torch/rnnoise/rnnoise.py) i sesja (denoise.c).

Sieć: conv1(k=3) → conv2(k=3) → GRU×3 → [conv2, gru1, gru2, gru3] → gainy + VAD.
Dwa sploty bez paddingu widzą 5 ramek cech; gain dotyczy przedostatniej, więc
sieć ma 10 ms wyprzedzenia (w treningu cele [3:-1], na żywo `delayed_X`).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from rnnoise2_dsp import (
    FFT_DIV,
    FRAME_SIZE,
    HALF_WINDOW,
    NB_BANDS,
    NB_FEATURES,
    PCM_SCALE,
    WINDOW_SIZE,
    highpass_np,
    interp_gain_np,
    pitch_filter_np,
)
from rnnoise2_features import FrameAnalyzer

# Cele w treningu: gain[:, TARGET_OFFSET : T - 1] odpowiada wyjściom sieci.
TARGET_OFFSET = 3
_GAIN_DECAY = 0.6
# Wykładnik gainu w pauzach = siła · (1 + PAUSE_BOOST · (1 − vad)).
# VAD rośnie od razu, opada ×0.95 na ramkę (~0.5 s), żeby nie ścinać końcówek słów.
PAUSE_BOOST = 1.0
_VAD_RELEASE = 0.95


class RNNoise2(nn.Module):
    kind = "rnnoise2"
    hop = FRAME_SIZE
    n_fft = WINDOW_SIZE

    def __init__(self, input_dim=NB_FEATURES, output_dim=NB_BANDS, cond_size=128, gru_size=256):
        super().__init__()
        self.cond_size = cond_size
        self.gru_size = gru_size
        self.conv1 = nn.Conv1d(input_dim, cond_size, kernel_size=3)
        self.conv2 = nn.Conv1d(cond_size, gru_size, kernel_size=3)
        self.gru1 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.gru2 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.gru3 = nn.GRU(gru_size, gru_size, batch_first=True)
        self.dense_out = nn.Linear(4 * gru_size, output_dim)
        self.vad_dense = nn.Linear(4 * gru_size, 1)
        for gru in (self.gru1, self.gru2, self.gru3):
            for name, p in gru.named_parameters():
                if name.startswith("weight_hh_"):
                    nn.init.orthogonal_(p)

    @staticmethod
    def sizes_from_state(state: dict) -> dict:
        return {"cond_size": state["conv1.weight"].shape[0],
                "gru_size": state["gru1.weight_hh_l0"].shape[1]}

    def _head(self, cond, states):
        h = [None, None, None] if states is None else states
        g1, h1 = self.gru1(cond, h[0])
        g2, h2 = self.gru2(g1, h[1])
        g3, h3 = self.gru3(g2, h[2])
        cat = torch.cat([cond, g1, g2, g3], dim=-1)
        gain = torch.sigmoid(self.dense_out(cat))
        vad = torch.sigmoid(self.vad_dense(cat))
        return gain, vad, [h1, h2, h3]

    def forward(self, features: torch.Tensor, states=None):
        """features (B, T, 49) → gain (B, T-4, 24), vad (B, T-4, 1), stany GRU."""
        x = torch.tanh(self.conv1(features.transpose(1, 2)))
        x = torch.tanh(self.conv2(x)).transpose(1, 2)
        return self._head(x, states)

    @torch.no_grad()
    def step(self, feature: torch.Tensor, cache: dict | None):
        """Jedna ramka cech (49,) → gain (24,) dla POPRZEDNIEJ ramki, vad, cache."""
        if cache is None:
            cache = {
                "f": feature.new_zeros(2, feature.shape[-1]),
                "c1": feature.new_zeros(2, self.cond_size),
                "h": None,
            }
        f = torch.cat([cache["f"], feature.view(1, -1)], dim=0)
        c1 = torch.tanh(self.conv1(f.t().unsqueeze(0)))[0, :, 0]
        c1h = torch.cat([cache["c1"], c1.view(1, -1)], dim=0)
        c2 = torch.tanh(self.conv2(c1h.t().unsqueeze(0)))[0, :, 0]
        gain, vad, h = self._head(c2.view(1, 1, -1), cache["h"])
        cache = {"f": f[1:], "c1": c1h[1:], "h": h}
        return gain.view(-1), vad.view(()), cache


class _Delayed:
    __slots__ = ("X", "P", "Ex", "Ep", "Exp")

    def __init__(self):
        from rnnoise2_dsp import FREQ_SIZE
        self.X = np.zeros(FREQ_SIZE, dtype=np.complex128)
        self.P = np.zeros(FREQ_SIZE, dtype=np.complex128)
        self.Ex = np.zeros(NB_BANDS)
        self.Ep = np.zeros(NB_BANDS)
        self.Exp = np.zeros(NB_BANDS)


class FrameDenoiser:
    """rnnoise_process_frame (0.2) bez sieci: gain podaje `gain_fn(analiza)`.

    gain_fn zwraca gainy (24,) albo (gainy, vad). Wspólne dla sesji z modelem
    i dla oracle z idealnymi gainami, więc obie drogi mają tę samą syntezę,
    opóźnienie i wygładzanie.

    ablate: zbiór nazw kroków postprocessingu do WYŁĄCZENIA (tylko do ablacji):
        "pitch"  — filtr tonu,
        "decay"  — opadanie ograniczone g = max(g, 0.6·g_poprz),
        "jump"   — kompensacja skoku energii w zapamiętanym gainie.
    Domyślnie pusty — zachowanie identyczne jak wcześniej.
    """

    def __init__(self, pause_boost: float = PAUSE_BOOST, ablate=()):
        self.ablate = frozenset(ablate)
        self.analyzer = FrameAnalyzer()
        self.mem_hp = np.zeros(2)
        self.synthesis_mem = np.zeros(FRAME_SIZE)
        self.delayed = _Delayed()
        self.lastg = np.zeros(NB_BANDS)
        self.pause_boost = pause_boost
        self.vad = 1.0

    def process_frame(self, frame_int16: np.ndarray, gain_fn, strength: float = 1.0):
        x = highpass_np(frame_int16, self.mem_hp)
        a = self.analyzer(x)
        d = self.delayed
        y = d.X
        if not a["silence"]:
            out = gain_fn(a)
            g, vad = out if isinstance(out, tuple) else (out, 1.0)
            g = np.asarray(g, dtype=np.float64)
            self.vad = max(float(vad), _VAD_RELEASE * self.vad)
            if "pitch" not in self.ablate:
                y = pitch_filter_np(d.X / FFT_DIV, d.P / FFT_DIV, d.Ex, d.Ep, d.Exp, g) * FFT_DIV
            if "decay" not in self.ablate:
                g = np.maximum(g, _GAIN_DECAY * self.lastg)
            if "jump" in self.ablate:
                self.lastg = g.copy()
            else:
                # denoise.c: kompensacja skoku energii — klik nie dziedziczy wysokiego gainu
                self.lastg = np.minimum(1.0, g * (d.Ex + 1e-3) / (a["Ex"] + 1e-3))
            exponent = strength * (1.0 + self.pause_boost * (1.0 - self.vad))
            if exponent != 1.0:
                g = g ** exponent
            y = y * interp_gain_np(g)
        out = self._synthesis(y)
        d.X, d.P, d.Ex, d.Ep, d.Exp = a["X"], a["P"], a["Ex"], a["Ep"], a["Exp"]
        return out, a

    def _synthesis(self, spec):
        x = np.fft.irfft(spec, n=WINDOW_SIZE)
        x[:FRAME_SIZE] *= HALF_WINDOW
        x[FRAME_SIZE:] *= HALF_WINDOW[::-1]
        out = x[:FRAME_SIZE] + self.synthesis_mem
        self.synthesis_mem = x[FRAME_SIZE:].copy()
        return out


class _Chunker:
    """Paczki dowolnej długości → ramki 160 próbek (reszta czeka na następną paczkę)."""

    def __init__(self):
        self.buf = np.zeros(0, dtype=np.float64)

    def frames(self, samples):
        x = np.asarray(samples, dtype=np.float64).reshape(-1)
        if self.buf.size:
            x = np.concatenate([self.buf, x])
        n = len(x) // FRAME_SIZE
        self.buf = x[n * FRAME_SIZE:]
        return x[:n * FRAME_SIZE].reshape(n, FRAME_SIZE)


class RNNoise2Session:
    """Sesja na żywo. Opóźnienie: 2 ramki (20 ms) = okno + 10 ms wyprzedzenia sieci.

    strength: wykładnik na gainie (g**s). 1 = surowa sieć, 2 = podwójne tłumienie
    w dB. Bez progów — mowa przy g≈1 prawie się nie zmienia. W pauzach wykładnik
    rośnie z pause_boost (VAD sieci), w mowie zostaje równy strength.
    """

    latency = 2 * FRAME_SIZE

    def __init__(self, model: RNNoise2, device=None, strength: float = 1.0,
                 pause_boost: float = PAUSE_BOOST, ablate=()):
        self.model = model
        self.device = device or torch.device("cpu")
        self.strength = float(strength)
        self.pause_boost = float(pause_boost)
        self.ablate = frozenset(ablate)
        self.reset()

    def reset(self):
        self.core = FrameDenoiser(self.pause_boost, self.ablate)
        self.chunker = _Chunker()
        self.cache = None
        self.last_speech_ratio = 0.0

    def _gain(self, a):
        feat = torch.from_numpy(a["features"]).to(self.device)
        g, vad, self.cache = self.model.step(feat, self.cache)
        vad = float(vad)
        self.last_speech_ratio = 0.7 * self.last_speech_ratio + 0.3 * vad
        return g.cpu().numpy(), vad

    def process(self, samples: np.ndarray, strength: float | None = None) -> np.ndarray:
        if strength is not None:
            self.strength = float(strength)
        frames = self.chunker.frames(samples)
        if not len(frames):
            return np.zeros(0, dtype=np.float32)
        out = np.empty(frames.shape, dtype=np.float64)
        for i, f in enumerate(frames):
            out[i], a = self.core.process_frame(f * PCM_SCALE, self._gain, self.strength)
            if a["silence"]:
                self.last_speech_ratio *= 0.9
        return (out.reshape(-1) / PCM_SCALE).astype(np.float32)


def oracle_denoise2(mixed: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Idealne gainy (z czystego sygnału) przez tę samą syntezę — sufit tej architektury."""
    core = FrameDenoiser(pause_boost=0.0)
    clean_an = FrameAnalyzer()
    mem_c = np.zeros(2)
    n = min(len(mixed), len(clean)) // FRAME_SIZE
    out = np.empty((n, FRAME_SIZE))
    prev_ey = np.zeros(NB_BANDS)
    for i in range(n):
        sl = slice(i * FRAME_SIZE, (i + 1) * FRAME_SIZE)
        _, ey = clean_an.analysis(highpass_np(np.asarray(clean[sl], np.float64) * PCM_SCALE, mem_c))
        prev_ex = core.delayed.Ex
        g_prev = np.minimum(1.0, np.sqrt((prev_ey + 1e-3) / (prev_ex + 1e-3)))
        out[i], _ = core.process_frame(np.asarray(mixed[sl], np.float64) * PCM_SCALE,
                                       lambda a, g=g_prev: g)
        prev_ey = ey
    return (out.reshape(-1) / PCM_SCALE).astype(np.float32)
