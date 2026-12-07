"""Pobieranie i rozpakowanie podzielonego archiwum FSD50K eval audio."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

ZENODO = "https://zenodo.org/record/4060432/files"

FSD50K_EVAL_PARTS = (
    ("FSD50K.eval_audio.z01", f"{ZENODO}/FSD50K.eval_audio.z01?download=1",
     "3090670eaeecc013ca1ff84fe4442aeb"),
    ("FSD50K.eval_audio.zip", f"{ZENODO}/FSD50K.eval_audio.zip?download=1",
     "6fa47636c3a3ad5c7dfeba99f2637982"),
)

FSD50K_GROUND_TRUTH = (
    "FSD50K.ground_truth.zip",
    f"{ZENODO}/FSD50K.ground_truth.zip?download=1",
    "ca27382c195e37d2269c4c866dd73485",
)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, label: str, expected_md5: str | None = None) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_md5 and _md5(dest) != expected_md5:
            print(f"  [!] {dest.name} ma zły checksum — pobieram ponownie")
            dest.unlink()
        else:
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
    if expected_md5 and _md5(tmp) != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum {dest.name} się nie zgadza — spróbuj ponownie.")
    tmp.replace(dest)


def _find_7z() -> str | None:
    for name in ("7z", "7z.exe", "7za", "7za.exe"):
        found = shutil.which(name)
        if found:
            return found
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if not base:
            continue
        candidate = Path(base) / "7-Zip" / "7z.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _find_zip() -> str | None:
    for name in ("zip", "zip.exe"):
        found = shutil.which(name)
        if found:
            return found
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if not base:
            continue
        candidate = Path(base) / "Git" / "usr" / "bin" / "zip.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _locate_wav_dir(cache: Path) -> Path | None:
    preferred = cache / "FSD50K.eval_audio"
    if preferred.is_dir() and any(preferred.glob("*.wav")):
        return preferred
    for candidate in (cache / "eval_audio", cache):
        if list(candidate.glob("*.wav")):
            return candidate
    for candidate in cache.rglob("FSD50K.eval_audio"):
        if candidate.is_dir() and any(candidate.glob("*.wav")):
            return candidate
    return None


def _extract_with_7z(cache: Path, zlast: Path) -> Path:
    seven = _find_7z()
    if not seven:
        raise RuntimeError("Brak 7-Zip. Zainstaluj z https://www.7-zip.org/")
    print("  rozpakowuję FSD50K eval audio (7-Zip, archiwum wieloczęściowe)…")
    result = subprocess.run(
        [seven, "x", str(zlast), f"-o{cache}", "-y"],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "7-Zip nie rozpakował FSD50K eval audio.\n"
            + (result.stderr or result.stdout or "")[:500])
    audio_dir = _locate_wav_dir(cache)
    if audio_dir is None:
        raise RuntimeError("7-Zip zakończył się OK, ale nie znaleziono plików .wav.")
    print(f"  rozpakowano → {audio_dir} ({len(list(audio_dir.glob('*.wav')))} plików)")
    return audio_dir


def _extract_with_zip_merge(cache: Path, zlast: Path) -> Path:
    zip_exe = _find_zip()
    if not zip_exe:
        raise RuntimeError("Brak narzędzia zip (Git for Windows).")

    merged = cache / "FSD50K.eval_audio.merged.zip"
    if merged.is_file():
        merged.unlink()

    print("  łączę części FSD50K (zip -s 0)…")
    result = subprocess.run(
        [zip_exe, "-s", "0", str(zlast), "--out", str(merged)],
        capture_output=True, text=True)
    if result.returncode != 0:
        merged.unlink(missing_ok=True)
        raise RuntimeError(
            "zip -s 0 nie połączył archiwum.\n"
            + (result.stderr or result.stdout or "")[:500])

    print("  rozpakowuję połączone archiwum…")
    with zipfile.ZipFile(merged) as zf:
        zf.extractall(cache)
    audio_dir = _locate_wav_dir(cache)
    if audio_dir is None:
        raise RuntimeError("Po rozpakowaniu nie znaleziono plików .wav.")
    return audio_dir


def ensure_eval_audio(cache: Path) -> Path:
    """Pobiera obie części eval audio i zwraca katalog z .wav."""
    for fname, url, md5 in FSD50K_EVAL_PARTS:
        download_file(url, cache / fname, fname, md5)

    audio_dir = _locate_wav_dir(cache)
    if audio_dir is not None:
        print(f"  [ok] FSD50K eval audio: {len(list(audio_dir.glob('*.wav')))} plików")
        return audio_dir

    zlast = cache / "FSD50K.eval_audio.zip"
    bad_merged = cache / "FSD50K.eval_audio.merged.zip"
    if bad_merged.is_file():
        bad_merged.unlink()

    if _find_7z():
        return _extract_with_7z(cache, zlast)
    return _extract_with_zip_merge(cache, zlast)


def ensure_ground_truth(cache: Path) -> Path:
    fname, url, md5 = FSD50K_GROUND_TRUTH
    dest = cache / fname
    download_file(url, dest, "FSD50K ground truth", md5)
    eval_csv = cache / "FSD50K.ground_truth" / "eval.csv"
    if not eval_csv.is_file():
        with zipfile.ZipFile(dest) as zf:
            zf.extractall(cache)
    if not eval_csv.is_file():
        for p in cache.rglob("eval.csv"):
            return p
        raise RuntimeError("Brak eval.csv w FSD50K ground_truth.")
    return eval_csv
