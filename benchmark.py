"""Benchmark RNNoise2 na danych, których model nie widział w treningu.

Użycie:
    python benchmark.py                              # 8 klipów na scenariusz
    python benchmark.py --n 20                       # więcej klipów (dokładniej)
    python benchmark.py --weights a.pth b.pth        # porównanie kilku wag
    python benchmark.py --save                       # pierwszy klip scenariusza → bench_out/

Dane: 12 mówców LibriSpeech i 5% plików hałasu odłożonych z treningu
(rnnoise2_data.build_test_pools). Mowa ma prawdziwe pauzy (VAD + zerowanie,
jak w treningu) i głośność RMS 0.05.

Tory:
    bez przetwarzania — wejście
    oracle            — idealne gainy z czystego sygnału przez tę samą syntezę (sufit)
    <wagi> sX         — sesja jak w aplikacji, siła X, wzmocnienie pauz z VAD
    <wagi> s1 bez VAD — siła 1 bez wzmocnienia pauz (do porównania)

Miary (pierwsza 1 s pominięta — rozgrzewka stanów sieci):
    SI-SDR    — czystość głosu w dB, wyżej = lepiej
    STOI      — zrozumiałość mowy 0…1, wyżej = lepiej
    PESQ      — jakość mowy 1…4.5 (tylko gdy zainstalowany pakiet `pesq`)
    mowa      — dB zachowanej mowy w ramkach mowa+hałas, 0 = nietknięta
    hał.mowa  — dB resztki hałasu pod mową względem wejścia, niżej = lepiej
    hał.pauza — dB hałasu w pauzach względem wejścia, niżej = lepiej
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import scipy.signal
import soundfile as sf
import torch

from rnnoise2_data import build_test_pools, clear_vad, viterbi_vad, _fill
from rnnoise2_dsp import FRAME_SIZE, HP_A, HP_B, SAMPLE_RATE
from rnnoise2_model import RNNoise2, RNNoise2Session, oracle_denoise2
from train_config import RNN2_BEST

try:
    from pystoi import stoi as _stoi
except ImportError:
    _stoi = None
try:
    from pesq import pesq as _pesq
except ImportError:
    _pesq = None

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

SECONDS = 8
WARMUP = SAMPLE_RATE
FRAME = 256
LEVEL_RMS = 0.05
SEED = 20261025


# ------------------------------------------------------------ scenariusze --
def _speech(pools, rng, n):
    x = _fill(pools[0], n, rng, gap_prob=0.3, max_gap_s=2.5).astype(np.float64)
    t = n // FRAME_SIZE
    vad = viterbi_vad((x[:t * FRAME_SIZE].reshape(t, FRAME_SIZE) ** 2).sum(axis=1))
    return clear_vad(x, vad)


def _active_rms(x):
    f = _frames(x)
    r = np.sqrt((f ** 2).mean(axis=1))
    active = r > 0.1 * r.max() if r.max() > 0 else r >= 0
    return float(np.sqrt(np.mean(f[active] ** 2))) if active.any() else 0.0


def _at_snr(speech, noise, snr_db):
    s, z = _active_rms(speech), float(np.sqrt(np.mean(noise ** 2)))
    return noise * (s / max(z, 1e-9) / 10 ** (snr_db / 20)) if z > 0 else noise


def sc_keyboard(pools, rng, n):
    x = _speech(pools, rng, n)
    fg = _fill(pools[2], n, rng, gap_prob=0.35, max_gap_s=2.0)
    return x + _at_snr(x, fg, rng.uniform(0, 10)), x


def sc_ambient(pools, rng, n):
    x = _speech(pools, rng, n)
    bg = _fill(pools[1], n, rng)
    return x + _at_snr(x, bg, rng.uniform(3, 15)), x


def sc_discord(pools, rng, n):
    x = _speech(pools, rng, n)
    bg = _at_snr(x, _fill(pools[1], n, rng), rng.uniform(5, 20))
    fg = _at_snr(x, _fill(pools[2], n, rng, gap_prob=0.35, max_gap_s=2.0), rng.uniform(0, 10))
    return x + bg + fg, x


def sc_noise_only(pools, rng, n):
    noise = _fill(pools[1], n, rng) + 0.7 * _fill(pools[2], n, rng, gap_prob=0.35, max_gap_s=2.0)
    return noise * (0.02 / max(float(np.sqrt(np.mean(noise ** 2))), 1e-9)), np.zeros(n)


SCENARIOS = (
    ("mowa+klawiatura", sc_keyboard),
    ("mowa+tło", sc_ambient),
    ("mowa+tło+klawiatura", sc_discord),
    ("sam hałas", sc_noise_only),
)


def build_clips(pools, n_per):
    n = SECONDS * SAMPLE_RATE
    clips = []
    for si, (name, fn) in enumerate(SCENARIOS):
        for k in range(n_per):
            rng = np.random.default_rng(SEED + 1000 * si + k)
            mixed, clean = fn(pools, rng, n)
            if np.abs(clean).max() > 0:
                g = LEVEL_RMS / max(_level(clean), 1e-9)
                mixed, clean = mixed * g, clean * g
            peak = float(np.abs(mixed).max())
            if peak > 0.99:
                mixed, clean = mixed * (0.99 / peak), clean * (0.99 / peak)
            clips.append((name, mixed.astype(np.float32), clean.astype(np.float32)))
    return clips


def _frames(x):
    n = len(x) // FRAME
    return x[:n * FRAME].reshape(n, FRAME)


def _level(x):
    return float(np.quantile(np.sqrt((_frames(x) ** 2).mean(axis=1)), 0.8))


# ------------------------------------------------------------------- miary --
def si_sdr(est, ref, cap_db=40.0):
    """Sufit 40 dB: klip bez hałasu po rozgrzewce dałby ~+120 dB i zdominował średnią."""
    est = est - est.mean()
    ref = ref - ref.mean()
    proj = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12) * ref
    sig = np.sum(proj ** 2)
    return 10 * np.log10((sig + 1e-12) / (np.sum((est - proj) ** 2) + 10 ** (-cap_db / 10) * sig + 1e-12))


def metrics(est, ref, mix):
    est, ref, mix = est[WARMUP:], ref[WARMUP:], mix[WARMUP:]
    ef, rf, mf = _frames(est), _frames(ref), _frames(mix)
    r_rms = np.sqrt((rf ** 2).mean(axis=1))
    m_rms = np.sqrt((mf ** 2).mean(axis=1))
    has_speech = np.abs(ref).max() > 1e-4
    out = {k: np.nan for k in ("sisdr", "stoi", "pesq", "keep", "under", "pause")}
    if has_speech:
        out["sisdr"] = si_sdr(est, ref)
        if _stoi is not None:
            out["stoi"] = _stoi(ref, est, SAMPLE_RATE, extended=False)
        if _pesq is not None:
            try:
                out["pesq"] = _pesq(SAMPLE_RATE, ref, est, "wb")
            except Exception:
                pass

    speech = (r_rms >= 0.4 * LEVEL_RMS) & (m_rms > r_rms * 1.12)
    if speech.any():
        dot = (ef[speech] * rf[speech]).sum(axis=1)
        ref_e = (rf[speech] ** 2).sum(axis=1)
        out["keep"] = 20 * np.log10(max(dot.sum() / ref_e.sum(), 1e-3))
        resid = ef[speech] - (dot / np.maximum(ref_e, 1e-12))[:, None] * rf[speech]
        out["under"] = 10 * np.log10(((resid ** 2).sum() + 1e-12)
                                     / (((mf - rf)[speech] ** 2).sum() + 1e-12))

    pause = (r_rms < 1e-5) & (m_rms > 1e-3)
    if pause.any():
        out["pause"] = 10 * np.log10(((ef[pause] ** 2).sum() + 1e-12) / ((mf[pause] ** 2).sum() + 1e-12))
    return out


# -------------------------------------------------------------------- tory --
def _align(out, n, lag=RNNoise2Session.latency):
    out = out[lag:]
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out[:n].astype(np.float32)


def session_runner(model, strength=1.0, pause_boost=None):
    kw = {} if pause_boost is None else {"pause_boost": pause_boost}

    def run(mixed, clean):
        return _align(RNNoise2Session(model, strength=strength, **kw).process(mixed), len(mixed))
    return run


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model = RNNoise2(**RNNoise2.sizes_from_state(state))
    model.load_state_dict(state)
    return model.eval()


def load_systems(weights):
    systems = [("bez przetwarzania", None),
               ("oracle", lambda m, c: _align(oracle_denoise2(m, c), len(m)))]
    for path in weights:
        if not os.path.exists(path):
            print(f"Brak pliku {path} — pomijam")
            continue
        model = load_model(path)
        tag = os.path.splitext(os.path.basename(path))[0].replace("denoiser_", "")[:14]
        if len(weights) == 1:
            tag = "model"
        systems.append((f"{tag} s1 bez VAD", session_runner(model, 1.0, pause_boost=0.0)))
        for s in (1.0, 1.5, 2.0):
            systems.append((f"{tag} s{s:g}", session_runner(model, s)))
    return systems


def _fmt(v):
    return f"{'—':>11}" if v is None or np.isnan(v) else f"{v:>+11.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8, help="klipów na scenariusz")
    parser.add_argument("--weights", nargs="+", default=[RNN2_BEST])
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    pools = build_test_pools()
    if not all(pools):
        raise SystemExit("Brak danych testowych (odłożeni mówcy / hałasy) — sprawdź ścieżki w rnnoise2_data.py")
    clips = build_clips(pools, args.n)
    systems = load_systems(args.weights)
    print(f"{len(clips)} klipów × {len(systems)} torów | mowa: {len(pools[0][0].files)} plików "
          f"odłożonych mówców | hałas: {sum(len(p.files) for p in pools[1] + pools[2])} plików testowych")
    if _pesq is None:
        print("PESQ wyłączone (brak pakietu `pesq` — wymaga Microsoft C++ Build Tools)")
    print()

    # Referencja po tym samym HPF 90 Hz co sesja — inaczej faza filtra przy
    # 100–300 Hz obniża SI-SDR nawet idealnym gainom.
    hp = lambda x: scipy.signal.lfilter(HP_B, HP_A, x).astype(np.float32)
    refs = [(hp(c), hp(m)) for _, m, c in clips]
    results = {name: {} for name, _ in systems}
    for sys_name, run in systems:
        for (sc_name, mixed, clean), (ref, mix_ref) in zip(clips, refs):
            out = mix_ref if run is None else run(mixed, clean)
            results[sys_name].setdefault(sc_name, []).append(metrics(out, ref, mix_ref))
            if args.save and len(results[sys_name][sc_name]) == 1:
                os.makedirs("bench_out", exist_ok=True)
                tag = f"{sc_name}_{sys_name}".replace(" ", "_").replace("+", "_")
                sf.write(os.path.join("bench_out", f"{tag}.wav"), out, SAMPLE_RATE)

    keys = (("sisdr", "SI-SDR"), ("stoi", "STOI"), ("pesq", "PESQ"),
            ("keep", "mowa"), ("under", "hał.mowa"), ("pause", "hał.pauza"))
    keys = tuple(k for k in keys if not (k[0] == "pesq" and _pesq is None))
    for sc_name, _ in SCENARIOS:
        print(f"== {sc_name} ==")
        print(f"{'tor':<24}" + "".join(f"{label:>11}" for _, label in keys))
        for sys_name, _ in systems:
            rows = results[sys_name][sc_name]
            vals = []
            for k, _ in keys:
                col = [r[k] for r in rows if not np.isnan(r[k])]
                vals.append(float(np.mean(col)) if col else np.nan)
            print(f"{sys_name:<24}" + "".join(_fmt(v) for v in vals))
        print()
    print("SI-SDR, STOI, PESQ, mowa: wyżej = lepiej (mowa 0 dB = nietknięta). "
          "Hałas pod mową i w pauzie: niżej = lepiej.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    with torch.no_grad():
        main()
