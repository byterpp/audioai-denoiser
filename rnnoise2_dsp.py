"""RNNoise 0.2 (xiph, 2024) przeniesiony na 16 kHz.

Ramka 10 ms (160 próbek), okno 20 ms (320) — prążek co 50 Hz, dokładnie jak
48 kHz / 960 w oryginale. Dzięki temu tablica pasm ERB `eband20ms` z denoise.c
pasuje 1:1 do 8 kHz: bierzemy krawędzie do 140 (7 kHz) i zamykamy na 160.

Pasma, interpolacja gainów i DCT są macierzami — numpy (sesja na żywo) i torch
(trening na GPU) liczą dokładnie to samo.

Skala: próbki ×32768 (int16), widmo / N jak opus_fft. Przy tej skali energie
pasm są takie same jak w 48 kHz / 960, więc stałe z denoise.c (cisza 0.04,
podłoga logarytmu 1e-2, offsety −12/−4) znaczą to samo.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.signal
import torch

SAMPLE_RATE = 16000
FRAME_SIZE = 160
WINDOW_SIZE = 320
FREQ_SIZE = WINDOW_SIZE // 2 + 1
PCM_SCALE = 32768.0
FFT_DIV = float(WINDOW_SIZE)

# eband20ms z denoise.c (0.2) do 7 kHz, ostatnia krawędź = Nyquist (bin 160).
EBAND = (0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47, 53, 60,
         68, 77, 87, 98, 110, 124, 140, 160)
NB_BANDS = len(EBAND) - 2
NB_FEATURES = 2 * NB_BANDS + 1

SILENCE_ENERGY = 0.04          # denoise.c: E < 0.04 → nie ruszaj stanu sieci
TRAIN_SILENCE_ENERGY = 0.1     # dump_features: E < 0.1 → gain bez etykiety
GAIN_MASK_ENERGY = 5e-2        # Ey < 5e-2 i Ex < 5e-2 → gain bez etykiety

# Okres tonu krtaniowego 20–256 próbek (62–800 Hz), jak 60–768 przy 48 kHz.
PITCH_MIN_PERIOD = 20
PITCH_MAX_PERIOD = 256
PITCH_FRAME_SIZE = 320
PITCH_BUF_SIZE = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE

# Butterworth 90 Hz. DC-blocker z denoise.c jest liczony na 48 kHz i przy 16 kHz
# praktycznie nic nie tnie; 90 Hz usuwa dudnienie biurka i brum, mowy nie rusza.
HP_B, HP_A = (np.asarray(c, dtype=np.float64)
              for c in scipy.signal.butter(2, 90.0, btype="high", fs=SAMPLE_RATE))


def _half_window() -> np.ndarray:
    """Okno Vorbisa: sin(½π·sin²(½π(i+½)/N)). Spełnia warunek Princena-Bradleya,
    więc analiza + synteza bez zmiany gainów odtwarza sygnał idealnie."""
    i = np.arange(FRAME_SIZE)
    t = np.sin(0.5 * np.pi * (i + 0.5) / FRAME_SIZE)
    return np.sin(0.5 * np.pi * t * t)


HALF_WINDOW = _half_window()


def highpass_np(x: np.ndarray, zi: np.ndarray) -> np.ndarray:
    """HPF ramka po ramce; zi (2,) przechowuje stan filtra i jest aktualizowany."""
    y, zf = scipy.signal.lfilter(HP_B, HP_A, np.asarray(x, dtype=np.float64), zi=zi)
    zi[:] = zf
    return y


def highpass_torch(x: torch.Tensor) -> torch.Tensor:
    """Ten sam HPF na całym klipie (B, L) — trening."""
    import torchaudio.functional as taf
    a = torch.as_tensor(HP_A, device=x.device, dtype=x.dtype)
    b = torch.as_tensor(HP_B, device=x.device, dtype=x.dtype)
    return taf.lfilter(x, a, b, clamp=False)


# ---------------------------------------------------------------- pitch --
# Znormalizowana korelacja bieżącej ramki z przeszłością (na sygnale 2× zdecymowanym)
# + korekta oktawy: jeśli 1/2, 1/3 lub 1/4 okresu koreluje prawie tak samo,
# to ona jest podstawową (odpowiednik remove_doubling z pitch.c).
def _pitch_lags():
    return PITCH_MIN_PERIOD // 2, PITCH_MAX_PERIOD // 2, PITCH_FRAME_SIZE // 2


def estimate_pitch_period_np(pitch_buf: np.ndarray) -> int:
    buf = np.asarray(pitch_buf, dtype=np.float64)
    ds = 0.5 * (buf[0::2] + buf[1::2])
    min_lag, max_lag, x_len = _pitch_lags()
    x = ds[-x_len:]
    xx = float(np.dot(x, x)) + 1e-8
    scores = np.full(max_lag - min_lag + 1, -1.0)
    for lag in range(min_lag, max_lag + 1):
        y = ds[-(x_len + lag):-lag]
        xy = float(np.dot(x, y))
        if xy > 0.0:
            scores[lag - min_lag] = xy * xy / (xx * (float(np.dot(y, y)) + 1e-8))
    best = int(np.argmax(scores))
    best_s, lag = float(scores[best]), float(min_lag + best)
    if best_s > 0.0:
        for k in (2, 3, 4):
            sub = int(round(lag / k))
            if min_lag <= sub < lag and scores[sub - min_lag] >= 0.85 * best_s:
                lag = float(sub)
                break
    return int(np.clip(round(lag * 2), PITCH_MIN_PERIOD, PITCH_MAX_PERIOD))


def estimate_pitch_period_torch(pitch_buf: torch.Tensor) -> torch.Tensor:
    """(N, PITCH_BUF_SIZE) → (N,) — ta sama miara co wersja numpy."""
    ds = 0.5 * (pitch_buf[..., 0::2] + pitch_buf[..., 1::2])
    min_lag, max_lag, x_len = _pitch_lags()
    x = ds[..., -x_len:]
    xx = (x * x).sum(-1).clamp(min=1e-8)
    scores = []
    for lag in range(min_lag, max_lag + 1):
        y = ds[..., -(x_len + lag):-lag]
        xy = (x * y).sum(-1)
        s = xy * xy / (xx * (y * y).sum(-1).clamp(min=1e-8))
        scores.append(torch.where(xy > 0, s, torch.full_like(s, -1.0)))
    scores = torch.stack(scores, dim=-1)
    best_s, best_i = scores.max(dim=-1)
    origin = best_i.to(ds.dtype) + float(min_lag)
    lag = origin.clone()
    taken = torch.zeros_like(best_s, dtype=torch.bool)
    for k in (2, 3, 4):
        sub = torch.round(origin / k)
        idx = (sub - min_lag).long().clamp(0, scores.shape[-1] - 1)
        s = scores.gather(1, idx.unsqueeze(1)).squeeze(1)
        take = (sub >= min_lag) & (sub < origin) & (best_s > 0) & (s >= 0.85 * best_s) & ~taken
        lag = torch.where(take, sub, lag)
        taken |= take
    return (lag * 2.0).round().long().clamp(PITCH_MIN_PERIOD, PITCH_MAX_PERIOD)


def _band_energy_matrix() -> np.ndarray:
    """(FREQ_SIZE, NB_BANDS): compute_band_energy z denoise.c jako macierz.

    Trójkątne pasma wokół EBAND[1..NB]. Skrajne sumy łączone ×2/3 jak w C.
    Bin Nyquista (160) nie wchodzi do sumy — tak jak bin ≥ eband[NB+1] w C.
    """
    s = np.zeros((FREQ_SIZE, NB_BANDS + 2))
    for i in range(NB_BANDS + 1):
        size = EBAND[i + 1] - EBAND[i]
        for j in range(size):
            frac = j / size
            s[EBAND[i] + j, i] += 1.0 - frac
            s[EBAND[i] + j, i + 1] += frac
    s[:, 1] = (s[:, 0] + s[:, 1]) * 2.0 / 3.0
    s[:, NB_BANDS] = (s[:, NB_BANDS] + s[:, NB_BANDS + 1]) * 2.0 / 3.0
    return s[:, 1:NB_BANDS + 1].copy()


def _interp_matrix() -> np.ndarray:
    """(NB_BANDS, FREQ_SIZE): interp_band_gain z denoise.c jako macierz."""
    m = np.zeros((NB_BANDS, FREQ_SIZE))
    for i in range(1, NB_BANDS):
        size = EBAND[i + 1] - EBAND[i]
        for j in range(size):
            frac = j / size
            m[i - 1, EBAND[i] + j] = 1.0 - frac
            m[i, EBAND[i] + j] = frac
    m[0, :EBAND[1]] = 1.0
    m[NB_BANDS - 1, EBAND[NB_BANDS]:] = 1.0
    return m


def _dct_matrix() -> np.ndarray:
    """(NB_BANDS, NB_BANDS) DCT-II: out = in @ D, jak dct() w denoise.c."""
    d = np.zeros((NB_BANDS, NB_BANDS))
    for i in range(NB_BANDS):
        for j in range(NB_BANDS):
            d[j, i] = math.cos((j + 0.5) * i * math.pi / NB_BANDS)
            if i == 0:
                d[j, i] *= math.sqrt(0.5)
    return d * math.sqrt(2.0 / NB_BANDS)


BAND_E = _band_energy_matrix()
INTERP = _interp_matrix()
DCT = _dct_matrix()


# ---------------------------------------------------------------- numpy --
def band_energy_np(spec: np.ndarray) -> np.ndarray:
    return (spec.real ** 2 + spec.imag ** 2) @ BAND_E


def band_corr_np(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return (x.real * p.real + x.imag * p.imag) @ BAND_E


def interp_gain_np(g: np.ndarray) -> np.ndarray:
    return g @ INTERP


def apply_window_np(x: np.ndarray) -> np.ndarray:
    out = x.copy()
    out[:FRAME_SIZE] *= HALF_WINDOW
    out[FRAME_SIZE:] *= HALF_WINDOW[::-1]
    return out


def log_spread_np(ex: np.ndarray) -> np.ndarray:
    """Ly z denoise.c: log10 z podłogą i maskowaniem w dół o 1.5 na pasmo."""
    ly = np.log10(1e-2 + ex)
    log_max, follow = -2.0, -2.0
    for i in range(NB_BANDS):
        ly[i] = max(log_max - 7.0, max(follow - 1.5, ly[i]))
        log_max = max(log_max, ly[i])
        follow = max(follow - 1.5, ly[i])
    return ly


def pitch_filter_np(x: np.ndarray, p: np.ndarray, ex: np.ndarray, ep: np.ndarray,
                    exp: np.ndarray, g: np.ndarray) -> np.ndarray:
    """rnn_pitch_filter z denoise.c (0.2). ex/ep w tej samej skali co x/p."""
    r = np.where(
        exp > g, 1.0,
        np.sqrt(np.clip(exp ** 2 * (1 - g ** 2) / (0.001 + g ** 2 * (1 - exp ** 2)), 0.0, 1.0)))
    r = r * np.sqrt(ex / (1e-8 + ep))
    out = x + interp_gain_np(r) * p
    new_e = band_energy_np(out)
    return out * interp_gain_np(np.sqrt(ex / (1e-8 + new_e)))


# ---------------------------------------------------------------- torch --
class BandOps(torch.nn.Module):
    """Te same macierze jako bufory — idą na GPU razem z modułem cech."""

    def __init__(self):
        super().__init__()
        self.register_buffer("band_e", torch.from_numpy(BAND_E).float())
        self.register_buffer("interp", torch.from_numpy(INTERP).float())
        self.register_buffer("dct", torch.from_numpy(DCT).float())
        self.register_buffer("half_window", torch.from_numpy(HALF_WINDOW).float())

    def window(self, frames: torch.Tensor) -> torch.Tensor:
        hw = self.half_window
        return torch.cat([frames[..., :FRAME_SIZE] * hw,
                          frames[..., FRAME_SIZE:] * hw.flip(-1)], dim=-1)

    def energy(self, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        return (re * re + im * im) @ self.band_e

    def corr(self, xr, xi, pr, pi) -> torch.Tensor:
        return (xr * pr + xi * pi) @ self.band_e

    def log_spread(self, ex: torch.Tensor) -> torch.Tensor:
        ly = torch.log10(1e-2 + ex)
        log_max = torch.full_like(ly[..., :1], -2.0)
        follow = log_max.clone()
        cols = []
        for i in range(NB_BANDS):
            col = torch.maximum(log_max - 7.0, torch.maximum(follow - 1.5, ly[..., i:i + 1]))
            log_max = torch.maximum(log_max, col)
            follow = torch.maximum(follow - 1.5, col)
            cols.append(col)
        return torch.cat(cols, dim=-1)
