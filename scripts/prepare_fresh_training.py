#!/usr/bin/env python3
"""Pobranie danych pod trening RNNoise2 od zera.

Kolejność:
  1. Mowa (LJSpeech, CMU Arctic) + tło (ESC-50, FSD50K)
  2. Impulsy (ESC-50, FSD50K, syntetyczne kliki)
  3. (Zalecane) własne nagrania: scripts/record_samples.py

LibriSpeech train-clean-100 i hałasy DNS pobiera się osobno (ścieżki w rnnoise2_data.py).

Potem:
    python train_rnnoise2.py --fresh

Użycie:
    python scripts/prepare_fresh_training.py
    python scripts/prepare_fresh_training.py --skip-fsd50k
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}\n")
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fsd50k", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    data_cmd = [py, str(ROOT / "scripts/download_training_data.py")]
    if not args.skip_fsd50k:
        data_cmd.append("--with-fsd50k")
    run(data_cmd)

    noise_cmd = [py, str(ROOT / "scripts/download_training_noise.py")]
    if not args.skip_fsd50k:
        noise_cmd.append("--with-fsd50k")
    run(noise_cmd)

    print("\n" + "=" * 60)
    print("Dane gotowe. ZALECANE przed treningiem:")
    print("  python scripts/record_samples.py room       # 5 min tła Twojego pokoju")
    print("  python scripts/record_samples.py keyboard   # 5 min Twojej klawiatury")
    print("  python train_rnnoise2.py --fresh")
    print("=" * 60)


if __name__ == "__main__":
    main()
