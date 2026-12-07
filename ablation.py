"""Ablacja postprocessingu RNNoise2 — ile daje każdy krok po sieci.

Użycie:
    python ablation.py                 # 8 klipów na scenariusz
    python ablation.py --n 20          # dokładniej (do pracy)
    python ablation.py --workers 1     # bez równoległości
    python ablation.py --n 20 --strength 2   # siła jak w aplikacji

Te same klipy testowe co benchmark.py (mówcy i hałasy spoza treningu).
Każdy wariant = pełna sesja z JEDNYM krokiem wyłączonym, siła z --strength (domyślnie 1.0).
Bez ponownego treningu: zmienia się tylko to, co dzieje się po sieci.

Wynik: tabela na ekranie + ablation_results.md + ablation_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

# (nazwa, ablate, pause_boost)  pause_boost None = domyślny z modelu
VARIANTS = (
    ("pełny system",              (),                         None),
    ("bez filtra tonu",           ("pitch",),                 None),
    ("bez opadania 0,6",          ("decay",),                 None),
    ("bez kompensacji skoku",     ("jump",),                  None),
    ("bez wzmocnienia pauz (VAD)", (),                        0.0),
    ("sama sieć",                 ("pitch", "decay", "jump"), 0.0),
)
REFERENCES = ("bez przetwarzania", "oracle", "RNNoise xiph (48 kHz)")

KEYS = (("sisdr", "SI-SDR"), ("stoi", "STOI"), ("pesq", "PESQ"),
        ("keep", "mowa"), ("under", "hał.mowa"), ("pause", "hał.pauza"))


def _xiph_runner():
    """Oryginalny RNNoise xiph (rnnoise.dll z pakietu pyrnnoise, wołany wprost przez
    ctypes — wrapper pyrnnoise nie działa z obecną wersją `av`). 16→48→16 kHz.
    None, jeśli biblioteki nie ma."""
    import ctypes
    import importlib.util
    try:
        from scipy.signal import resample_poly
        spec = importlib.util.find_spec("pyrnnoise")
        lib_dir = list(spec.submodule_search_locations)[0]
        names = [n for n in os.listdir(lib_dir) if n.startswith("rnnoise") and n.endswith((".dll", ".so", ".dylib"))]
        lib = ctypes.CDLL(os.path.join(lib_dir, names[0]))
    except Exception:
        return None
    lib.rnnoise_create.restype = ctypes.c_void_p
    lib.rnnoise_create.argtypes = [ctypes.c_void_p]
    lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
    lib.rnnoise_process_frame.restype = ctypes.c_float
    lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                          ctypes.POINTER(ctypes.c_float)]
    fs = 480

    def run(mixed, clean):
        x48 = resample_poly(mixed.astype(np.float64), 3, 1) * 32768.0
        n = len(x48) // fs
        st = lib.rnnoise_create(None)
        y48 = np.zeros(n * fs, dtype=np.float32)
        buf_in = np.zeros(fs, dtype=np.float32)
        buf_out = np.zeros(fs, dtype=np.float32)
        p_in = buf_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        p_out = buf_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        for i in range(n):
            buf_in[:] = x48[i * fs:(i + 1) * fs]
            lib.rnnoise_process_frame(st, p_out, p_in)
            y48[i * fs:(i + 1) * fs] = buf_out
        lib.rnnoise_destroy(st)
        y = resample_poly(y48.astype(np.float64) / 32768.0, 1, 3)
        # wyrównanie opóźnienia korelacją (biblioteka ma własne opóźnienie)
        n = min(len(y), len(mixed))
        best, lag_best = -np.inf, 0
        for lag in range(0, 1600, 16):
            c = np.dot(y[lag:n], mixed[:n - lag])
            if c > best:
                best, lag_best = c, lag
        y = y[lag_best:]
        if len(y) < len(mixed):
            y = np.pad(y, (0, len(mixed) - len(y)))
        return y[:len(mixed)].astype(np.float32)
    return run


def _job(args):
    """Jeden tor na wszystkich klipach. Osobny proces — wszystko budowane od zera."""
    name, n_per, weights, strength = args
    warnings.filterwarnings("ignore")
    import scipy.signal
    import torch
    torch.set_num_threads(1)
    import benchmark as B
    from rnnoise2_dsp import HP_A, HP_B
    from rnnoise2_model import RNNoise2Session, oracle_denoise2

    pools = B.build_test_pools()
    clips = B.build_clips(pools, n_per)
    hp = lambda x: scipy.signal.lfilter(HP_B, HP_A, x).astype(np.float32)

    run = None
    if name == "oracle":
        run = lambda m, c: B._align(oracle_denoise2(m, c), len(m))
    elif name == "RNNoise xiph (48 kHz)":
        run = _xiph_runner()
        if run is None:
            return name, None, 0.0, "brak pakietu pyrnnoise"
    elif name != "bez przetwarzania":
        _, ablate, pause_boost = next(v for v in VARIANTS if v[0] == name)
        model = B.load_model(weights)
        kw = {"ablate": ablate}
        if pause_boost is not None:
            kw["pause_boost"] = pause_boost
        run = lambda m, c: B._align(RNNoise2Session(model, strength=strength, **kw).process(m), len(m))

    res, t_proc, audio_s = {}, 0.0, 0.0
    with torch.no_grad():
        for sc_name, mixed, clean in clips:
            ref, mix_ref = hp(clean), hp(mixed)
            if run is None:
                out = mix_ref
            else:
                t0 = time.perf_counter()
                out = run(mixed, clean)
                t_proc += time.perf_counter() - t0
                audio_s += len(mixed) / B.SAMPLE_RATE
                if name == "RNNoise xiph (48 kHz)":
                    out = hp(out)
            res.setdefault(sc_name, []).append(B.metrics(out, ref, mix_ref))
    rtf = t_proc / audio_s if audio_s else 0.0
    return name, res, rtf, ""


def _mean(rows, k):
    col = [r[k] for r in rows if not np.isnan(r[k])]
    return float(np.mean(col)) if col else float("nan")


def _f(v, w=10):
    return f"{'—':>{w}}" if v is None or np.isnan(v) else f"{v:>+{w}.2f}"


def main():
    import benchmark as B
    from train_config import RNN2_BEST

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8, help="klipów na scenariusz")
    p.add_argument("--weights", default=RNN2_BEST)
    p.add_argument("--strength", type=float, default=1.0, help="siła odszumiania (jak suwak w aplikacji)")
    p.add_argument("--workers", type=int, default=min(len(VARIANTS) + 3, os.cpu_count() or 1))
    args = p.parse_args()
    if not os.path.exists(args.weights):
        raise SystemExit(f"Brak wag {args.weights}")

    names = list(REFERENCES) + [v[0] for v in VARIANTS]
    jobs = [(n, args.n, args.weights, args.strength) for n in names]
    t0 = time.time()
    print(f"Ablacja: {len(names)} torów × {len(B.SCENARIOS)} scenariuszy × {args.n} klipów "
          f"(wagi: {args.weights}, siła: {args.strength:g}, procesy: {args.workers})", flush=True)
    results = {}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for name, res, rtf, note in ex.map(_job, jobs):
                results[name] = (res, rtf, note)
                print(f"  gotowe: {name}" + (f" ({note})" if note else ""), flush=True)
    else:
        for j in jobs:
            name, res, rtf, note = _job(j)
            results[name] = (res, rtf, note)
            print(f"  gotowe: {name}" + (f" ({note})" if note else ""), flush=True)

    has_pesq = any(
        not np.isnan(r["pesq"]) for res, _, _ in results.values() if res
        for rows in res.values() for r in rows)
    keys = tuple(k for k in KEYS if k[0] != "pesq" or has_pesq)

    md, rows_csv = [], []
    md.append("# Ablacja postprocessingu RNNoise2\n")
    md.append(f"Wagi: `{args.weights}`, {args.n} klipów/scenariusz, siła {args.strength:g}, "
              f"dane spoza treningu. Czas: {time.time() - t0:.0f} s.\n")
    for sc_name, _ in B.SCENARIOS:
        head = f"{'tor':<28}" + "".join(f"{lab:>10}" for _, lab in keys) + f"{'RTF':>8}"
        print(f"\n== {sc_name} ==\n{head}")
        md.append(f"\n## {sc_name}\n")
        md.append("| tor | " + " | ".join(lab for _, lab in keys) + " | RTF |")
        md.append("|---" * (len(keys) + 2) + "|")
        for name in names:
            res, rtf, note = results[name]
            if res is None:
                print(f"{name:<28} {note}")
                md.append(f"| {name} | " + " | ".join("—" for _ in keys) + f" | {note} |")
                continue
            vals = [_mean(res[sc_name], k) for k, _ in keys]
            rtf_s = f"{rtf:.3f}" if rtf else "—"
            print(f"{name:<28}" + "".join(_f(v) for v in vals) + f"{rtf_s:>8}")
            md.append(f"| {name} | " + " | ".join(
                "—" if np.isnan(v) else f"{v:+.2f}" for v in vals) + f" | {rtf_s} |")
            rows_csv.append([sc_name, name] + [f"{v:.4f}" for v in vals] + [f"{rtf:.4f}"])

    legend = ("SI-SDR, STOI, PESQ, mowa: wyżej = lepiej (mowa 0 dB = nietknięta). "
              "hał.mowa i hał.pauza: niżej = lepiej. RTF = czas liczenia / długość audio "
              "(1 rdzeń; < 1 = szybciej niż czas rzeczywisty).")
    print("\n" + legend)
    md.append("\n" + legend + "\n")
    suffix = "" if args.strength == 1.0 else f"_s{args.strength:g}"
    with open(f"ablation_results{suffix}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(f"ablation_results{suffix}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenariusz", "tor"] + [lab for _, lab in keys] + ["RTF"])
        w.writerows(rows_csv)
    print(f"Zapisano: ablation_results{suffix}.md, ablation_results{suffix}.csv")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
