#!/usr/bin/env python3
"""Pobiera hałasy impulsowe (klawiatura, mysz, kliknięcia) do treningu.

Domyślny katalog:
    data/noise_impulsive   (or $AUDIOAI_ROOT/noise_impulsive)

Użycie:
    python scripts/download_training_noise.py          # ESC-50 + FSD50K eval (impulsy)
    python scripts/download_training_noise.py --full   # + MUSAN (duży, ~11 GB)

Zmienne:
    AUDIOAI_NOISE_IMPULSIVE  - katalog docelowy
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

# Impulsowe etykiety FSD50K (AudioSet ontology)
FSD50K_IMPULSIVE_LABELS = frozenset({
    "Typing",
    "Computer keyboard",
    "Mouse",
    "Clicking",
    "Tap",
    "Finger snapping",
    "Scratching",
    "Computer mouse",
    "Keyboard (musical)",  # rzadko, ale szerokie pasmo
    "Sliding door",
    "Drawer open or close",
})

ESC50_IMPULSIVE = frozenset({
    "keyboard_typing",
    "mouse_click",
    "clicking",
    "door_wood_knock",
    "glass_breaking",
})

MUSAN_URL = "https://openslr.trmal.net/resources/17/musan.tar.gz"
ESC50_CSV = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
ESC50_AUDIO = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{name}"



def _data_root() -> Path:
    env = os.environ.get("AUDIOAI_ROOT")
    return Path(env).expanduser() if env else Path(__file__).resolve().parents[1] / "data"

def default_out_dir() -> Path:
    env = os.environ.get("AUDIOAI_NOISE_IMPULSIVE")
    if env:
        return Path(env).expanduser()
    return _data_root() / "noise_impulsive"


def _download(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [ok] {label}: {dest}")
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


def generate_synthetic_clicks(out: Path, count: int = 600) -> int:
    """Syntetyczne kliki/klawiatura — zawsze dostępne, bez pobierania."""
    import numpy as np
    import soundfile as sf

    target = out / "synthetic"
    existing = list(target.glob("*.wav"))
    if len(existing) >= count // 2:
        print(f"  [ok] syntetyczne: {len(existing)} plików w {target}")
        return len(existing)

    target.mkdir(parents=True, exist_ok=True)
    sr = 44100
    duration = 3.0
    n = int(sr * duration)
    rng = np.random.default_rng(42)
    made = 0
    for i in range(count):
        x = np.zeros(n, dtype=np.float32)
        n_events = rng.integers(4, 18)
        for _ in range(n_events):
            pos = rng.integers(0, max(1, n - 128))
            dur = int(rng.integers(6, 64))
            amp = float(rng.uniform(0.1, 0.9))
            t = np.arange(dur, dtype=np.float32)
            decay = np.exp(-t / float(rng.uniform(3.0, 18.0)))
            burst = amp * decay * rng.standard_normal(dur).astype(np.float32)
            end = min(n, pos + dur)
            x[pos:end] += burst[: end - pos]
        # czasem ciągłe „pisanie”
        if rng.random() < 0.35:
            pos = rng.integers(0, n // 2)
            for j in range(rng.integers(8, 35)):
                p = pos + j * int(rng.integers(40, 120))
                if p >= n - 32:
                    break
                d = int(rng.integers(4, 20))
                t = np.arange(d, dtype=np.float32)
                x[p:p + d] += float(rng.uniform(0.05, 0.35)) * np.exp(-t / 5.0) * rng.standard_normal(d)
        peak = np.abs(x).max()
        if peak > 1e-6:
            x = (x / peak * rng.uniform(0.3, 0.95)).astype(np.float32)
        sf.write(target / f"synthetic_click_{i:04d}.wav", x, sr)
        made += 1
    print(f"  syntetyczne: wygenerowano {made} plików → {target}")
    return made


def setup_esc50(out: Path, cache: Path) -> int:
    """ESC-50: pojedyncze pliki z GitHub (repo bez LFS w zip)."""
    target = out / "esc50"
    if any(target.glob("*.wav")):
        n = len(list(target.glob("*.wav")))
        print(f"  [ok] ESC-50: {n} plików w {target}")
        return n

    csv_path = cache / "esc50.csv"
    if not csv_path.is_file():
        print("  pobieram metadane ESC-50…")
        urllib.request.urlretrieve(ESC50_CSV, csv_path)

    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("category") not in ESC50_IMPULSIVE:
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
    print(f"  ESC-50: {count} plików → {target}")
    return count


def setup_fsd50k(out: Path, cache: Path) -> int:
    """FSD50K eval: tylko klipy z etykietami impulsowymi."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fsd50k_utils import ensure_eval_audio, ensure_ground_truth

    target = out / "fsd50k"
    if any(target.glob("*.wav")):
        n = len(list(target.glob("*.wav")))
        print(f"  [ok] FSD50K: {n} plików w {target}")
        return n

    print("  FSD50K eval = 2 pliki (~5.8 GB): .z01 + .zip — oba są wymagane")
    audio_dir = ensure_eval_audio(cache)
    eval_csv = ensure_ground_truth(cache)

    wanted = set()
    with open(eval_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels = {s.strip() for s in row.get("labels", "").split(",") if s.strip()}
            if labels & FSD50K_IMPULSIVE_LABELS:
                wanted.add(row["fname"])

    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for fname in sorted(wanted):
        src = audio_dir / f"{fname}.wav"
        if not src.is_file():
            continue
        shutil.copy2(src, target / f"{fname}.wav")
        count += 1
    print(f"  FSD50K: skopiowano {count} plików impulsowych → {target}")
    return count


def setup_musan_noise(out: Path, cache: Path) -> int:
    """MUSAN: tylko katalog noise/ (~60 plików ambient + mechaniczne)."""
    target = out / "musan_noise"
    if any(target.glob("*.wav")):
        n = len(list(target.glob("*.wav")))
        print(f"  [ok] MUSAN noise: {n} plików w {target}")
        return n

    archive = cache / "musan.tar.gz"
    _download(MUSAN_URL, archive, "MUSAN (~11 GB)")

    print("  rozpakowuję MUSAN (tylko noise/)…")
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            norm = member.name.replace("\\", "/")
            if "/noise/" not in norm or not norm.endswith(".wav"):
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            name = Path(norm).name
            dst = target / f"musan_{name}"
            with open(dst, "wb") as outf:
                shutil.copyfileobj(f, outf)
            count += 1
    print(f"  MUSAN noise: {count} plików → {target}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Pobierz hałasy impulsowe do treningu.")
    parser.add_argument("--full", action="store_true",
                        help="Pobierz też MUSAN (~11 GB). Bez tego: ESC-50 + FSD50K.")
    parser.add_argument("--with-fsd50k", action="store_true",
                        help="Pobierz FSD50K eval (~2.9 GB). Domyślnie: tylko syntetyczne + ESC-50.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Katalog wyjściowy (domyślnie AUDIOAI_NOISE_IMPULSIVE)")
    args = parser.parse_args()

    out = (args.out or default_out_dir()).resolve()
    cache = out / "_download_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Katalog hałasów impulsowych: {out}\n")

    total = 0
    total += generate_synthetic_clicks(out)
    total += setup_esc50(out, cache)
    if args.with_fsd50k:
        total += setup_fsd50k(out, cache)
    else:
        print("  (pominięto FSD50K — dodaj --with-fsd50k dla większej bazy)")
    if args.full:
        total += setup_musan_noise(out, cache)

    print(f"\nGotowe. Łącznie {total} plików w {out}")
    print("Ustaw przed treningiem:")
    print(f"  export AUDIOAI_NOISE_IMPULSIVE={out}")


if __name__ == "__main__":
    main()
