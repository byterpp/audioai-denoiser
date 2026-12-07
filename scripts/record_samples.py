#!/usr/bin/env python3
"""Nagrania z TWOJEGO mikrofonu do treningu RNNoise2 — największy zysk jakości.

Użycie:
    python scripts/record_samples.py room              # 5 min: cisza w pokoju (wentylator, PC)
    python scripts/record_samples.py keyboard          # 5 min: pisanie, BEZ mówienia
    python scripts/record_samples.py mouse             # 2 min: kliki i scroll, bez mówienia
    python scripts/record_samples.py voice             # 10–15 min: czytanie na głos w CICHYM pokoju
    python scripts/record_samples.py room --seconds 120 --device 3
    python scripts/record_samples.py --list-devices

Pliki trafiają do local_recordings/<rodzaj>/ (zmienna AUDIOAI_LOCAL).
Trening (train_rnnoise2.py) dobiera je automatycznie; pełną wagę dostają
po ~5 min nagrań danego rodzaju (mysz: ~2 min).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import sounddevice as sd
except ImportError:
    raise SystemExit("Zainstaluj: pip install sounddevice")

from rnnoise2_data import LOCAL_DIR  # noqa: E402

SR = 16000
DEFAULT_SECONDS = {"room": 300, "keyboard": 300, "mouse": 120, "voice": 600}
HINTS = {
    "room": "Siedź cicho, niech pracuje komputer/wentylator jak zwykle. Nie mów.",
    "keyboard": "Pisz normalnie (różne tempo, spacje, enter, przerwy). Nie mów.",
    "mouse": "Klikaj, scrolluj, przesuwaj mysz po podkładce. Nie mów.",
    "voice": "Czytaj na głos dowolny tekst, normalnie, z naturalnymi pauzami.\n"
             "  Pokój musi być CICHY (wyłącz wentylator, nie pisz) — to jest czysty cel.",
}


def pick_device(arg):
    if arg is None:
        return sd.default.device[0]
    if not arg.isdigit():
        for idx, dev in enumerate(sd.query_devices()):
            if arg.lower() in dev["name"].lower() and dev["max_input_channels"] > 0:
                return idx
        raise SystemExit(f"Nie znaleziono mikrofonu: {arg}")
    return int(arg)


def record(device, seconds):
    info = sd.query_devices(device)
    rates = [SR, int(info["default_samplerate"])]
    for rate in rates:
        try:
            sd.check_input_settings(device=device, samplerate=rate, channels=1)
        except Exception:
            continue
        chunks, total, block = [], 0, rate // 4
        try:
            with sd.InputStream(device=device, samplerate=rate, channels=1,
                                dtype="float32", blocksize=block) as stream:
                while total < seconds * rate:
                    data, _ = stream.read(block)
                    chunks.append(data[:, 0].copy())
                    total += len(data)
                    print(f"\r  {total / rate:5.1f} s / {seconds} s", end="", flush=True)
        except KeyboardInterrupt:
            print("\n  przerwano — zapisuję to, co jest")
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        if rate != SR and audio.size:
            import soxr
            audio = soxr.resample(audio, rate, SR, quality="HQ").astype(np.float32)
        return audio
    raise SystemExit(f"Mikrofon {info['name']} nie przyjmuje ani {SR} Hz, ani {rates[1]} Hz.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", nargs="?", choices=sorted(DEFAULT_SECONDS))
    parser.add_argument("--seconds", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices or not args.kind:
        print(sd.query_devices())
        print(f"\nDomyślne wejście: {sd.default.device[0]}")
        return

    device = pick_device(args.device)
    seconds = args.seconds or DEFAULT_SECONDS[args.kind]
    out_dir = Path(LOCAL_DIR) / args.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Nagrywam '{args.kind}' przez {seconds} s z [{device}] {sd.query_devices(device)['name']}")
    print(f"  {HINTS[args.kind]}")
    print("  Start za 3 s… (Ctrl+C kończy wcześniej)")
    time.sleep(3)
    audio = record(device, seconds)
    if audio.size < SR or float(np.abs(audio).max()) < 1e-5:
        raise SystemExit("\nNagranie puste albo za krótkie — sprawdź mikrofon (--list-devices).")
    path = out_dir / f"{args.kind}_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    sf.write(path, audio, SR)
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(audio ** 2))) + 1e-12)
    print(f"\nZapisano {path} ({len(audio) / SR:.0f} s, poziom {rms_db:.1f} dBFS)")


if __name__ == "__main__":
    main()
