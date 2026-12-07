"""Dane treningowe jak dump_features.c (RNNoise 0.2), generowane w locie.

Sekwencja = ciągła mowa z pauzami + tło (bg) + opcjonalnie hałas pierwszego
planu (fg: klawiatura, stuki, kliki). Kroki z dump_features.c:

  * VAD Viterbiego z energii czystej mowy i WYZEROWANIE mowy poza VAD —
    cel w pauzach to prawdziwa cisza, nie szum pokoju z nagrania lektora,
  * głośność mowy −45…+10 dB, hałas −30…+25 dB względem mowy,
  * 1/8 bez tła, 1/12 prawie czyste (hałas ×0.03),
  * losowy filtr 2. rzędu osobno na mowie, tle i fg (rand_resp),
  * losowe pasmo (lowpass 3 kHz…), pogłos (cel: wczesne odbicia),
  * przesterowanie wejścia (1/4) i kwantyzacja 16 bit (1/2).

Różnice: fg w połowie sekwencji (u xiph 1/8) — klawiatura to główny problem
na Discordzie — i dodatkowe pauzy między wypowiedziami, bo LibriSpeech
prawie ich nie ma.

Źródła: mowa LibriSpeech/CMU Arctic/LJSpeech, tło DNS Challenge (AudioSet),
FSD50K i ESC-50 bez głosów ludzkich, plus własne nagrania (scripts/record_samples.py).
Do testów odłożonych jest 12 mówców LibriSpeech i co 20. plik hałasu
(build_test_pools) — trening ich nie widzi.
"""
from __future__ import annotations

import csv
import math
import os
import zlib
from dataclasses import dataclass

import numpy as np
import scipy.signal
import soundfile as sf
import soxr
import torch
from torch.utils.data import Dataset

from rnnoise2_dsp import FRAME_SIZE, FREQ_SIZE, SAMPLE_RATE

# Root folder with training data (see README). Override with AUDIOAI_ROOT or the per-folder variables below.
AI_MIC = os.environ.get("AUDIOAI_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))


def _env_dir(var, *default):
    return os.path.expandvars(os.path.expanduser(os.environ.get(var, os.path.join(AI_MIC, *default))))


LIBRI_DIR = _env_dir("AUDIOAI_CLEAN", "cleanvoice", "train-clean-100", "LibriSpeech", "train-clean-100")
EXTRA_SPEECH_DIR = _env_dir("AUDIOAI_CLEAN_EXTRA", "cleanvoice_extra")
AMBIENT_DIR = _env_dir("AUDIOAI_NOISE_AMBIENT", "noise_ambient")
IMPULSIVE_DIR = _env_dir("AUDIOAI_NOISE_IMPULSIVE", "noise_impulsive")
LOCAL_DIR = _env_dir("AUDIOAI_LOCAL", "local_recordings")
DNS_DIR = _env_dir("AUDIOAI_NOISE_DNS", "noise")
TEST_NOISE_EVERY = 20
FSD_EVAL_AUDIO = os.path.join(AMBIENT_DIR, "_download_cache", "FSD50K.eval_audio")
FSD_EVAL_CSV = os.path.join(AMBIENT_DIR, "_download_cache", "FSD50K.ground_truth", "eval.csv")

VOICE_LABELS = {
    "Chatter", "Cheering", "Child_speech_and_kid_speaking", "Chuckle_and_chortle",
    "Conversation", "Crowd", "Crying_and_sobbing", "Female_singing",
    "Female_speech_and_woman_speaking", "Giggle", "Human_group_actions", "Human_voice",
    "Laughter", "Male_singing", "Male_speech_and_man_speaking", "Screaming", "Shout",
    "Singing", "Speech", "Speech_synthesizer", "Whispering", "Yell",
}
KEYBOARD_LABELS = {"Typing", "Computer_keyboard", "Typewriter"}
DESK_LABELS = {
    "Tap", "Knock", "Clapping", "Finger_snapping", "Tick", "Thump_and_thud", "Slam",
    "Writing", "Crumpling_and_crinkling", "Cupboard_open_or_close", "Drawer_open_or_close",
    "Cutlery_and_silverware", "Dishes_and_pots_and_pans", "Scissors", "Zipper_(clothing)",
    "Chewing_and_mastication",
}
# ESC-50: 20 crying_baby, 26 laughing — głos, nie hałas
ESC50_VOICE = {20, 26}

SEQ_SECONDS = 20
P_NO_BG = 1 / 8
P_FG = 1 / 2
P_QUIET = 1 / 12
P_REVERB = 0.4
P_CLIP = 1 / 4
P_QUANT = 1 / 2
P_GAPS = 0.5


def _audio_files(root):
    out = []
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, names in os.walk(root):
        if "_download_cache" in dirpath.replace("\\", "/").split("/"):
            dirnames.clear()
            continue
        out.extend(os.path.join(dirpath, n) for n in names if n.lower().endswith((".wav", ".flac")))
    return sorted(out)


def _esc50_ok(path):
    try:
        return int(os.path.splitext(os.path.basename(path))[0].split("-")[-1]) not in ESC50_VOICE
    except ValueError:
        return True


@dataclass
class Pool:
    name: str
    files: list
    weight: float


def _fsd_eval_lists():
    if not (os.path.isfile(FSD_EVAL_CSV) and os.path.isdir(FSD_EVAL_AUDIO)):
        return [], [], []
    bg, kb, desk = [], [], []
    with open(FSD_EVAL_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels = set(row["labels"].split(","))
            if labels & VOICE_LABELS:
                continue
            path = os.path.join(FSD_EVAL_AUDIO, f"{row['fname']}.wav")
            if labels & KEYBOARD_LABELS:
                kb.append(path)
            elif labels & DESK_LABELS:
                desk.append(path)
            else:
                bg.append(path)
    return bg, kb, desk


def _local_weight(files, weight, full_seconds=300.0):
    """Własne nagrania: pełna waga dopiero od ~5 min, inaczej sieć wkuje jeden plik."""
    seconds = 0.0
    for p in files:
        try:
            info = sf.info(p)
            seconds += info.frames / info.samplerate
        except Exception:
            pass
    return weight * min(1.0, seconds / full_seconds)


HOLDOUT_SPEAKERS = 12


def _libri_split():
    """(trening, odłożeni mówcy). Ostatnich 12 mówców nie ma w treningu —
    benchmark sprawdza na nich, czy model nie ścina obcego głosu."""
    if not os.path.isdir(LIBRI_DIR):
        return [], []
    speakers = sorted(d for d in os.listdir(LIBRI_DIR) if os.path.isdir(os.path.join(LIBRI_DIR, d)))
    held = set(speakers[-HOLDOUT_SPEAKERS:])
    train, test = [], []
    for spk in speakers:
        (test if spk in held else train).extend(_audio_files(os.path.join(LIBRI_DIR, spk)))
    return train, test


def holdout_speech_files():
    return _libri_split()[1]


def _dns_noise_files():
    """Hałasy DNS Challenge (AudioSet, 10 s, 48 kHz). Tylko pliki z głównego
    folderu — podfoldery to duplikaty z drugiego rozpakowania."""
    if not os.path.isdir(DNS_DIR):
        return []
    return sorted(os.path.join(DNS_DIR, n) for n in os.listdir(DNS_DIR)
                  if n.lower().endswith(".wav"))


def is_test_noise(path):
    """Co 20. plik hałasu (po sumie kontrolnej nazwy) jest tylko do testów."""
    return zlib.crc32(os.path.basename(path).encode("utf-8")) % TEST_NOISE_EVERY == 0


def _noise_groups():
    """(tło, pierwszy plan) jako listy (nazwa, pliki, waga, czy_własne)."""
    fsd_bg, fsd_kb, fsd_desk = _fsd_eval_lists()
    esc_amb = [p for p in _audio_files(os.path.join(AMBIENT_DIR, "esc50_ambient")) if _esc50_ok(p)]
    if not fsd_bg:
        fsd_bg = _audio_files(os.path.join(AMBIENT_DIR, "fsd50k_ambient"))
    own_room = _audio_files(os.path.join(LOCAL_DIR, "room"))
    bg = [
        ("DNS (AudioSet)", _dns_noise_files(), 0.40, False),
        ("FSD50K", fsd_bg, 0.30, False),
        ("ESC-50", esc_amb, 0.10, False),
        ("własne tło", own_room, _local_weight(own_room, 0.25), True),
    ]
    esc_imp = [p for p in _audio_files(os.path.join(IMPULSIVE_DIR, "esc50")) if _esc50_ok(p)]
    own_kb = (_audio_files(os.path.join(IMPULSIVE_DIR, "local_keyboard"))
              + _audio_files(os.path.join(LOCAL_DIR, "keyboard")))
    own_mouse = _audio_files(os.path.join(LOCAL_DIR, "mouse"))
    fg = [
        ("FSD50K klawiatura", fsd_kb, 0.30, False),
        ("FSD50K biurko", fsd_desk, 0.20, False),
        ("ESC-50 kliki/klawiatura", esc_imp, 0.15, False),
        ("własna klawiatura", own_kb, _local_weight(own_kb, 0.25), True),
        ("własna mysz", own_mouse, _local_weight(own_mouse, 0.10, full_seconds=120.0), True),
        ("syntetyczne kliki", _audio_files(os.path.join(IMPULSIVE_DIR, "synthetic")), 0.05, False),
    ]
    return bg, fg


def _keep(group):
    return [p for p in group if p.files and p.weight > 0]


def _split(group, test):
    """Własne nagrania zostają w treningu w całości — jest ich za mało do odkładania."""
    out = []
    for name, files, weight, own in group:
        if own:
            if not test:
                out.append(Pool(name, files, weight))
            continue
        out.append(Pool(name, [p for p in files if is_test_noise(p) == test], weight))
    return _keep(out)


def build_pools():
    """Pule treningowe z wagami. Puste pule są pomijane, wagi renormalizowane przy losowaniu."""
    libri = _libri_split()[0]
    cmu = _audio_files(os.path.join(EXTRA_SPEECH_DIR, "cmu_arctic"))
    lj = _audio_files(os.path.join(EXTRA_SPEECH_DIR, "ljspeech"))
    own_voice = _audio_files(os.path.join(LOCAL_DIR, "voice"))
    speech = [
        Pool("librispeech", libri, 0.70),
        Pool("cmu_arctic", cmu, 0.12),
        Pool("ljspeech", lj, 0.08),
        Pool("własny głos", own_voice, _local_weight(own_voice, 0.10)),
    ]
    bg, fg = _noise_groups()
    return _keep(speech), _split(bg, test=False), _split(fg, test=False)


def build_test_pools():
    """Pule benchmarku: odłożeni mówcy LibriSpeech + odłożone 5% hałasów.
    Model wytrenowany po tym podziale nie słyszał żadnego z tych plików."""
    bg, fg = _noise_groups()
    speech = _keep([Pool("LibriSpeech (odłożeni mówcy)", holdout_speech_files(), 1.0)])
    return speech, _split(bg, test=True), _split(fg, test=True)


def describe_pools(pools):
    lines = []
    for title, group in zip(("mowa", "tło", "pierwszy plan"), pools):
        total = sum(p.weight for p in group) or 1.0
        parts = ", ".join(f"{p.name} {len(p.files)} ({100 * p.weight / total:.0f}%)" for p in group)
        lines.append(f"  {title}: {parts}")
    return "\n".join(lines)


# ------------------------------------------------------------- audio I/O --
def _read_segment(path, n, rng):
    """Losowy fragment ≤ n próbek @ 16 kHz (krótszy, jeśli plik jest krótszy)."""
    try:
        info = sf.info(path)
        sr = info.samplerate
        need = int(math.ceil(n * sr / SAMPLE_RATE)) + 16
        start = int(rng.integers(0, max(1, info.frames - need + 1)))
        x, _ = sf.read(path, start=start, frames=need, dtype="float32", always_2d=True)
    except Exception:
        return np.zeros(0, dtype=np.float32)
    x = x.mean(axis=1)
    if sr != SAMPLE_RATE:
        x = soxr.resample(x, sr, SAMPLE_RATE, quality="HQ")
    return np.asarray(x[:n], dtype=np.float32)


def _pick(pools, rng):
    w = np.array([p.weight for p in pools], dtype=np.float64)
    pool = pools[int(rng.choice(len(pools), p=w / w.sum()))]
    return pool.files[int(rng.integers(len(pool.files)))]


def _fill(pools, n, rng, gap_prob=0.0, max_gap_s=0.0):
    """Sklejanie fragmentów do długości n, z losowymi przerwami między nimi."""
    out = np.zeros(n, dtype=np.float32)
    pos = 0
    guard = 0
    while pos < n and guard < 64:
        guard += 1
        if gap_prob and rng.random() < gap_prob:
            pos += int(rng.uniform(0.2, max_gap_s) * SAMPLE_RATE)
            continue
        seg = _read_segment(_pick(pools, rng), n - pos, rng)
        if seg.size == 0:
            continue
        out[pos:pos + seg.size] = seg
        pos += seg.size
    return out


# ------------------------------------------------ elementy dump_features --
def _rand_filt(rng):
    if rng.integers(3) != 0:
        return 0.0, 0.0
    if rng.random() - 0.5 > 0:
        r = 0.7 * rng.random() ** 2
        theta = math.pi * rng.random() ** 2
        return -2 * r * math.cos(theta), r * r
    r0, r1 = 1.4 * (rng.random() - 0.5), 1.4 * (rng.random() - 0.5)
    return -r0 - r1, r0 * r1


def rand_resp(x, rng):
    a0, a1 = _rand_filt(rng)
    b0, b1 = _rand_filt(rng)
    return scipy.signal.lfilter([1.0, b0, b1], [1.0, a0, a1], x)


# Krzywa ważenia z weighted_rms() przeniesiona z 48 na 16 kHz (te same Hz biegunów).
_W_R = math.sqrt(0.895) ** 3
_W_T = 3 * math.acos(1.89 / (2 * math.sqrt(0.895)))
_W_B = [1.0, -2.0, 1.0]
_W_A = [1.0, -2 * _W_R * math.cos(_W_T), _W_R * _W_R]


def weighted_rms(x):
    y = scipy.signal.lfilter(_W_B, _W_A, x)
    return 0.9506 * math.sqrt(float(np.mean(y * y)) + 1e-15)


_P00, _P01, _P10, _P11 = 0.99, 0.01, 0.01, 0.99


def viterbi_vad(e):
    """Etykiety mowy z energii ramek czystego sygnału — port viterbi_vad()."""
    t = len(e)
    esig = math.sqrt(float(np.sum(e * e)) / t + 1e-30)
    enoise = 1.0 / math.sqrt(float(np.sum(1.0 / (1e-8 * esig * esig + e * e))) / t)
    p0 = (np.log(1e-15 + e) - math.log(enoise)) / (0.01 + math.log(esig) - math.log(enoise))
    p0 = np.clip(p0, 0.1, 0.9)
    p0 = 1.0 / (1.0 + ((1.0 - p0) / p0) ** 0.5)
    back = np.zeros((t, 2), dtype=np.int8)
    curr = 0.5
    for i in range(t):
        if curr * _P11 > (1 - curr) * _P01:
            back[i, 1], prior = 1, curr * _P11
        else:
            back[i, 1], prior = 0, (1 - curr) * _P01
        pspeech = prior * p0[i]
        if (1 - curr) * _P00 > curr * _P10:
            back[i, 0], prior = 0, (1 - curr) * _P00
        else:
            back[i, 0], prior = 1, curr * _P10
        pnoise = prior * (1 - p0[i])
        curr = pspeech / (pspeech + pnoise)
    vad = np.zeros(t, dtype=np.int8)
    vad[-1] = curr > 0.5
    for i in range(t - 2, -1, -1):
        vad[i] = back[i + 1, 1] if vad[i + 1] else back[i + 1, 0]
    for i in range(t - 1):
        if vad[i + 1]:
            vad[i] = 1
    for i in range(t - 1, 0, -1):
        if vad[i - 1]:
            vad[i] = 1
    return vad


def clear_vad(x, vad):
    """Zeruje mowę poza VAD, z rampą 10 ms na krawędziach — port clear_vad()."""
    ramp = np.arange(FRAME_SIZE) / FRAME_SIZE
    active = bool(vad[0])
    for i in range(len(vad)):
        sl = slice(i * FRAME_SIZE, (i + 1) * FRAME_SIZE)
        if not active:
            if i < len(vad) - 1 and vad[i + 1]:
                x[sl] *= ramp
                active = True
            else:
                x[sl] = 0.0
        elif i >= 1 and vad[i] == 0 and vad[i - 1] == 0:
            x[sl] *= 1.0 - ramp
            active = False
    return x


def _random_rir(rng):
    rt60 = rng.uniform(0.15, 0.8)
    n = int(rt60 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[:16] = 0.0
    drr_db = rng.uniform(-6.0, 12.0)
    tail *= 10 ** (-drr_db / 20) / math.sqrt(float(np.sum(tail * tail)) + 1e-12)
    rir = tail
    rir[0] = 1.0
    early = rir.copy()
    # load_rir(early): 10 ms bez zmian, 5 ms wygaszania, reszta zerowana
    e0, e1 = SAMPLE_RATE // 100, SAMPLE_RATE // 100 + SAMPLE_RATE // 200
    early[e0:e1] *= 1.0 - np.arange(e1 - e0) / (e1 - e0)
    early[e1:] = 0.0
    return rir, early


def _db(lo, *spans, rng):
    return lo + sum(rng.uniform(0.0, s) for s in spans)


def make_sequence(pools, rng, seconds=SEQ_SECONDS, p_fg=P_FG):
    """→ mixed, clean (float32, [-1,1]), vad (T,), lowpass (bin), noisy (bool)."""
    speech_pools, bg_pools, fg_pools = pools
    n = seconds * SAMPLE_RATE
    t = n // FRAME_SIZE

    x = _fill(speech_pools, n, rng, gap_prob=P_GAPS * 0.5, max_gap_s=3.0).astype(np.float64) * 32768.0
    noise = _fill(bg_pools, n, rng).astype(np.float64) * 32768.0 if bg_pools else np.zeros(n)
    use_fg = bool(fg_pools) and rng.random() < p_fg
    fg = (_fill(fg_pools, n, rng, gap_prob=0.35, max_gap_s=3.0).astype(np.float64) * 32768.0
          if use_fg else np.zeros(n))

    start = 0 if rng.integers(4) else int(-333 * math.log(max(rng.random(), 1e-9)))
    start = min(start, n)

    speech_gain = 10 ** (_db(-45.0, 45.0, 10.0, rng=rng) / 20)
    noise_gain = 10 ** (_db(-30.0, 40.0, 15.0, rng=rng) / 20)
    fg_gain = 10 ** (_db(-30.0, 40.0, 15.0, rng=rng) / 20) if use_fg else 0.0
    if rng.random() < P_NO_BG:
        noise_gain = 0.0
    if rng.random() < P_QUIET:
        noise_gain *= 0.03
        fg_gain *= 0.03
    noise_gain *= speech_gain
    fg_gain *= speech_gain

    lowpass = int(min(FREQ_SIZE, 3000.0 * 50.0 ** rng.random() / (SAMPLE_RATE / 320)))

    e = (x.reshape(t, FRAME_SIZE) ** 2).sum(axis=1)
    vad = viterbi_vad(e)

    x = rand_resp(x, rng)
    noise = rand_resp(noise, rng)
    fg = rand_resp(fg, rng)
    speech_rms, noise_rms, fg_rms = weighted_rms(x), weighted_rms(noise), weighted_rms(fg)

    vad[:start // FRAME_SIZE] = 0
    x = clear_vad(x, vad)

    x *= speech_gain * 3000.0 / (1.0 + speech_rms)
    noise *= noise_gain * 3000.0 / (1.0 + noise_rms)
    fg *= fg_gain * 3000.0 / (1.0 + fg_rms)
    xn = x + noise + fg
    if rng.random() < P_REVERB:
        rir, early = _random_rir(rng)
        x = scipy.signal.fftconvolve(x, early)[:n]
        xn = scipy.signal.fftconvolve(xn, rir)[:n]
    if rng.random() < P_CLIP:
        xn = np.clip(xn, -32767.0, 32767.0)
    if rng.random() < P_QUANT:
        xn = np.floor(0.5 + xn)

    noisy = noise_gain > 0 or fg_gain > 0
    return ((xn / 32768.0).astype(np.float32), (x / 32768.0).astype(np.float32),
            vad.astype(np.float32), lowpass, noisy)


class RNNoise2Dataset(Dataset):
    """Wirtualny zbiór: każdy indeks to nowa losowa sekwencja.

    deterministic=True: indeks → stałe ziarno (walidacja, benchmark).
    """

    def __init__(self, size, seconds=SEQ_SECONDS, deterministic=False, seed=0, pools=None,
                 p_fg=P_FG):
        self.size = int(size)
        self.seconds = seconds
        self.deterministic = deterministic
        self.seed = seed
        self.pools = pools or build_pools()
        self.p_fg = p_fg
        if not self.pools[0]:
            raise SystemExit(f"Brak mowy. Sprawdź {LIBRI_DIR} i {EXTRA_SPEECH_DIR}")
        if not self.pools[1]:
            raise SystemExit(f"Brak hałasów tła w {AMBIENT_DIR}")

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        rng = (np.random.default_rng(self.seed * 1_000_003 + idx) if self.deterministic
               else np.random.default_rng())
        mixed, clean, vad, lowpass, noisy = make_sequence(self.pools, rng, self.seconds, self.p_fg)
        return (torch.from_numpy(mixed), torch.from_numpy(clean), torch.from_numpy(vad),
                torch.tensor(lowpass), torch.tensor(noisy))
