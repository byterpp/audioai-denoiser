#!/usr/bin/env python3
"""Pobiera dodatkowe dane treningowe (mowa + hałasy tła).

Każdy zestaw jest ograniczony do ~5 GB (domyślnie). Bez --full nie pobiera
dużych archiwów FSD50K (~2.9 GB) — wtedy zostają LJSpeech + CMU + ESC-50.

Domyślne katalogi:
    mowa:   data/cleanvoice_extra   (or $AUDIOAI_ROOT/cleanvoice_extra)
    tło:    data/noise_ambient      (or $AUDIOAI_ROOT/noise_ambient)

Użycie:
    python scripts/download_training_data.py
    python scripts/download_training_data.py --with-fsd50k
    python scripts/download_training_data.py --speech-only

Zmienne:
    AUDIOAI_CLEAN_EXTRA   - katalog mowy
    AUDIOAI_NOISE_AMBIENT - katalog hałasów tła
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tarfile
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

MAX_BYTES_DEFAULT = 5 * 1024 ** 3

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
CMU_ARCTIC_BASE = "http://www.festvox.org/cmu_arctic/packed/{name}.tar.bz2"
CMU_SPEAKERS = (
    "cmu_us_bdl_arctic", "cmu_us_slt_arctic", "cmu_us_clb_arctic",
    "cmu_us_rms_arctic", "cmu_us_jmk_arctic", "cmu_us_awb_arctic",
    "cmu_us_ksp_arctic", "cmu_us_ljm_arctic",
)

ESC50_CSV = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC50_AUDIO = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{name}"

ESC50_AMBIENT = frozenset({
    "breathing", "coughing", "footsteps", "laughing", "snoring",
    "car_horn", "engine_idling", "siren", "street_music", "train",
    "airplane", "helicopter", "chainsaw", "fireworks", "hand_saw",
    "crackling_fire", "crickets", "rain", "thunderstorm", "wind",
    "can_opening", "washing_machine", "vacuum_cleaner", "clock_alarm",
    "clock_tick", "chirping_birds", "drinking_sipping", "eating",
    "toilet_flush", "pig", "rooster", "cow", "frog", "cat", "dog",
    "hen", "insects", "sheep", "crow",
})

FSD50K_AMBIENT_LABELS = frozenset({
    "Air conditioning", "Fan", "Mechanical fan", "Computer fan",
    "Wind", "Rain", "Thunderstorm", "Thunder", "Traffic noise",
    "Vehicle", "Engine", "Motor vehicle", "Idling",
    "Crowd", "Chatter", "Hubbub", "Babbling",
    "Breathing", "Snoring", "Hiss", "White noise", "Pink noise",
    "Hum", "Static", "Background noise",
    "Vacuum cleaner", "Dishes, pots, and pans",
    "Microwave oven", "Printer", "Cash register",
    "Water tap, faucet", "Sink (filling or washing)",
})



def _data_root() -> Path:
    env = os.environ.get("AUDIOAI_ROOT")
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[1] / "data"

def default_speech_dir() -> Path:
    env = os.environ.get("AUDIOAI_CLEAN_EXTRA")
    if env:
        return Path(env).expanduser()
    return _data_root() / "cleanvoice_extra"


def default_ambient_dir() -> Path:
    env = os.environ.get("AUDIOAI_NOISE_AMBIENT")
    if env:
        return Path(env).expanduser()
    return _data_root() / "noise_ambient"


def _download(url: str, dest: Path, label: str) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [ok] {label}: {dest.name} ({dest.stat().st_size // (1024**2)} MB)")
        return
    print(f"  pobieram {label}…")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def reporthook(block, block_size, total):
        if total <= 0:
            return
        done = block * block_size
        pct = min(100, done * 100 // total)
        mb = done / (1024 * 1024)
        tmb = total / (1024 * 1024)
        print(f"\r    {pct:3d}%  ({mb:.0f}/{tmb:.0f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=reporthook)
    print()
    tmp.replace(dest)


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def setup_ljspeech(out: Path, cache: Path, max_bytes: int) -> int:
    target = out / "ljspeech"
    existing = list(target.rglob("*.wav"))
    if existing:
        print(f"  [ok] LJSpeech: {len(existing)} plików w {target}")
        return len(existing)
    if _dir_size(out) > max_bytes:
        print("  pominięto LJSpeech — limit rozmiaru katalogu mowy")
        return 0

    archive = cache / "LJSpeech-1.1.tar.bz2"
    _download(LJSPEECH_URL, archive, "LJSpeech (~2.4 GB)")

    print("  rozpakowuję LJSpeech…")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(cache)
    src = cache / "LJSpeech-1.1" / "wavs"
    count = 0
    for wav in sorted(src.glob("*.wav")):
        shutil.copy2(wav, target / wav.name)
        count += 1
    print(f"  LJSpeech: {count} plików → {target}")
    return count


def setup_cmu_arctic(out: Path, cache: Path) -> int:

    target = out / "cmu_arctic"
    existing = list(target.rglob("*.wav"))
    if len(existing) >= 100:
        print(f"  [ok] CMU Arctic: {len(existing)} plików w {target}")
        return len(existing)

    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in CMU_SPEAKERS:
        archive = cache / f"{name}.tar.bz2"
        if not archive.is_file():
            url = CMU_ARCTIC_BASE.format(name=name)
            try:
                _download(url, archive, name)
            except Exception as exc:
                print(f"    pominięto {name}: {exc}")
                continue
        sub = target / name
        if sub.is_dir() and any(sub.glob("*.wav")):
            count += len(list(sub.glob("*.wav")))
            continue
        print(f"  rozpakowuję {name}…")
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(sub)
        count += len(list(sub.rglob("*.wav")))
    print(f"  CMU Arctic: {count} plików → {target}")
    return count


def setup_esc50_ambient(out: Path, cache: Path) -> int:
    import urllib.request

    target = out / "esc50_ambient"
    existing = list(target.glob("*.wav"))
    if existing:
        print(f"  [ok] ESC-50 ambient: {len(existing)} plików")
        return len(existing)

    csv_path = cache / "esc50.csv"
    if not csv_path.is_file():
        print("  pobieram metadane ESC-50…")
        urllib.request.urlretrieve(ESC50_CSV, csv_path)

    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("category") not in ESC50_AMBIENT:
                continue
            fname = row["filename"]
            dst = target / fname
            if dst.is_file():
                count += 1
                continue
            url = ESC50_AUDIO.format(name=fname)
            try:
                urllib.request.urlretrieve(url, dst)
                count += 1
            except Exception as exc:
                print(f"    pominięto {fname}: {exc}")
    print(f"  ESC-50 ambient: {count} plików → {target}")
    return count


def setup_fsd50k_ambient(out: Path, cache: Path, max_bytes: int) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fsd50k_utils import ensure_eval_audio, ensure_ground_truth

    target = out / "fsd50k_ambient"
    existing = list(target.glob("*.wav"))
    if existing:
        print(f"  [ok] FSD50K ambient: {len(existing)} plików")
        return len(existing)

    print("  FSD50K eval = 2 pliki (~5.8 GB): .z01 + .zip — oba są wymagane")
    audio_dir = ensure_eval_audio(cache)
    eval_csv = ensure_ground_truth(cache)

    wanted = set()
    with open(eval_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels = {s.strip() for s in row.get("labels", "").split(",") if s.strip()}
            if labels & FSD50K_AMBIENT_LABELS:
                wanted.add(row["fname"])

    target.mkdir(parents=True, exist_ok=True)
    copied_bytes = 0
    count = 0
    for fname in sorted(wanted):
        src = audio_dir / f"{fname}.wav"
        if not src.is_file():
            continue
        size = src.stat().st_size
        if copied_bytes + size > max_bytes:
            break
        dst = target / f"{fname}.wav"
        if not dst.is_file():
            shutil.copy2(src, dst)
        copied_bytes += size
        count += 1
    print(f"  FSD50K ambient: {count} plików ({copied_bytes // (1024**2)} MB) → {target}")
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Pobierz dodatkową mowę i realistyczne hałasy tła (≤5 GB / zestaw).")
    parser.add_argument("--speech-only", action="store_true",
                        help="Tylko LJSpeech + CMU Arctic.")
    parser.add_argument("--noise-only", action="store_true",
                        help="Tylko hałasy tła (ESC-50 + opcjonalnie FSD50K).")
    parser.add_argument("--with-fsd50k", action="store_true",
                        help="Pobierz FSD50K eval (2×~2.9 GB: .z01 + .zip) i wybierz ambient.")
    parser.add_argument("--max-gb", type=float, default=5.0,
                        help="Limit rozmiaru na jeden podzbiór (GB). Domyślnie 5.")
    parser.add_argument("--speech-dir", type=Path, default=None)
    parser.add_argument("--ambient-dir", type=Path, default=None)
    args = parser.parse_args()

    speech_dir = (args.speech_dir or default_speech_dir()).resolve()
    ambient_dir = (args.ambient_dir or default_ambient_dir()).resolve()
    max_bytes = int(args.max_gb * 1024 ** 3)

    speech_cache = speech_dir / "_download_cache"
    ambient_cache = ambient_dir / "_download_cache"
    speech_cache.mkdir(parents=True, exist_ok=True)
    ambient_cache.mkdir(parents=True, exist_ok=True)
    speech_dir.mkdir(parents=True, exist_ok=True)
    ambient_dir.mkdir(parents=True, exist_ok=True)

    print(f"Mowa (dodatkowa): {speech_dir}")
    print(f"Hałasy tła:        {ambient_dir}")
    print(f"Limit na podzbiór: {args.max_gb:.1f} GB\n")

    speech_n = ambient_n = 0
    if not args.noise_only:
        speech_n += setup_ljspeech(speech_dir, speech_cache, max_bytes)
        speech_n += setup_cmu_arctic(speech_dir, speech_cache)

    if not args.speech_only:
        ambient_n += setup_esc50_ambient(ambient_dir, ambient_cache)
        if args.with_fsd50k:
            ambient_n += setup_fsd50k_ambient(ambient_dir, ambient_cache, max_bytes)
        else:
            print("  (pominięto FSD50K ambient — dodaj --with-fsd50k)")

    print("\nGotowe.")
    if not args.noise_only:
        print(f"  mowa:   {speech_n} plików w {speech_dir}")
    if not args.speech_only:
        print(f"  tło:    {ambient_n} plików w {ambient_dir}")
    print("\nPrzed treningiem od zera:")
    print("  python scripts/download_training_data.py --with-fsd50k")
    print("  python train_rnnoise2.py --fresh")


if __name__ == "__main__":
    main()
