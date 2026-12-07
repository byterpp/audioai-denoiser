"""Trening RNNoise 0.2 @ 16 kHz — strata i harmonogram jak torch/rnnoise/train_rnnoise.py.

Uruchomienie:
    python train_rnnoise2.py                     # wznawia z checkpoint_rnnoise2.pth
    python train_rnnoise2.py --fresh             # od zera (stare wagi → archiwum)
    python train_rnnoise2.py --init wagi.pth     # dotrenowanie od podanych wag

Zapisywany model to średnia krocząca wag (EMA), nie ostatni krok.

Strata (xiph):
    t' = t · tanh(8t)²                    małe cele dociśnięte do zera → eliminacja
    L_g = mean((1 + 5·vad) · mask · (p^γ − t'^γ)²),  γ = 0.25
    L_v = mean(|2·vad − 1| · BCE(vad, p_vad))
    L = L_g + 0.001 · L_v
"""
from __future__ import annotations

import os

# Workery DataLoadera dziedziczą środowisko. Bez tego każdy odpala FFT/BLAS na
# wszystkich rdzeniach i główny proces nie nadąża wysyłać kerneli na GPU.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import math
import shutil
import sys
from datetime import datetime

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm import tqdm

from rnnoise2_data import RNNoise2Dataset, build_pools, describe_pools
from rnnoise2_features import FeatureBatchGPU
from rnnoise2_model import TARGET_OFFSET, RNNoise2
from train_config import (
    RNN2_BATCH, RNN2_BEST, RNN2_CHECKPOINT, RNN2_COND_SIZE, RNN2_EMA_DECAY, RNN2_EPOCHS,
    RNN2_FINETUNE_EPOCHS, RNN2_FINETUNE_LR, RNN2_GAMMA, RNN2_GRU_SIZE, RNN2_LR,
    RNN2_LR_DECAY, RNN2_SEQ_PER_EPOCH, RNN2_SEQ_SECONDS, RNN2_VAL_SEQ, RNN2_VERSION,
    RNN2_WORKERS, SAVE_EVERY_BATCHES,
)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    if os.path.exists(path):
        try:
            os.replace(path, path + ".bak")
        except OSError:
            pass
    os.replace(tmp, path)


def archive_old_weights():
    names = [n for n in (RNN2_CHECKPOINT, RNN2_CHECKPOINT + ".bak", RNN2_BEST, RNN2_BEST + ".bak")
             if os.path.isfile(n)]
    if not names:
        return
    backup = f"weights_rnnoise2_backup_{datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(backup, exist_ok=True)
    for n in names:
        shutil.move(n, os.path.join(backup, n))
    print(f"Stare wagi przeniesione do ./{backup}/")


def prepare_batch(feat, batch, device):
    mixed, clean, vad, lowpass, noisy = (t.to(device, non_blocking=True) for t in batch)
    with torch.no_grad():
        features, target, mask, _ = feat(mixed, clean, lowpass)
        # dump_features: bez mowy i bez hałasu nie ma czego uczyć
        empty = (~noisy.bool()).view(-1, 1) & (vad < 0.5)
        mask = mask * (~empty).unsqueeze(-1).float()
    t = features.shape[1]
    sl = slice(TARGET_OFFSET, t - 1)
    vad = vad[:, :t]
    return features, target[:, sl], mask[:, sl], vad[:, sl].unsqueeze(-1)


def rnnoise_loss(pred_gain, pred_vad, target, mask, vad, gamma=RNN2_GAMMA):
    target = target.clamp(min=0.0)
    target = target * torch.tanh(8.0 * target) ** 2
    e = pred_gain.clamp(min=1e-6) ** gamma - target ** gamma
    gain_loss = torch.mean((1.0 + 5.0 * vad) * mask * e * e)
    pv = pred_vad
    vad_loss = torch.mean(torch.abs(2.0 * vad - 1.0)
                          * (-vad * torch.log(0.01 + pv) - (1.0 - vad) * torch.log(1.01 - pv)))
    return gain_loss + 0.001 * vad_loss, gain_loss, vad_loss


@torch.no_grad()
def validate(model, feat, loader, device):
    model.eval()
    tot, n = 0.0, 0
    noise_g, noise_n = 0.0, 0.0
    speech_g, speech_n = 0.0, 0.0
    for batch in loader:
        features, target, mask, vad = prepare_batch(feat, batch, device)
        pred_gain, pred_vad, _ = model(features)
        _, gl, _ = rnnoise_loss(pred_gain, pred_vad, target, mask, vad)
        tot += gl.item()
        n += 1
        valid = mask > 0
        noise = valid & (target < 0.05)
        speech = valid & (target > 0.8)
        noise_g += pred_gain[noise].sum().item()
        noise_n += noise.sum().item()
        speech_g += pred_gain[speech].sum().item()
        speech_n += speech.sum().item()
    model.train()
    db = lambda v: 20 * math.log10(max(v, 1e-6))
    return (tot / max(n, 1), db(noise_g / max(noise_n, 1)), db(speech_g / max(speech_n, 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="od zera, stare wagi do archiwum")
    parser.add_argument("--init", metavar="PLIK.pth", default=None,
                        help="dotrenowanie: start od tych wag, nowy optymalizator, "
                             f"lr {RNN2_FINETUNE_LR:g}, {RNN2_FINETUNE_EPOCHS} epok")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Brak CUDA — trening RNNoise2 wymaga karty NVIDIA.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    init_state = None
    if args.init:
        init_state = torch.load(args.init, map_location="cpu", weights_only=False)
        if isinstance(init_state, dict) and "model" in init_state:
            init_state = init_state["model"]
    if args.fresh or args.init:
        archive_old_weights()

    pools = build_pools()
    print(f"RNNoise 0.2 @ 16 kHz | GPU {torch.cuda.get_device_name(0)}")
    print(describe_pools(pools))
    train_ds = RNNoise2Dataset(RNN2_SEQ_PER_EPOCH, RNN2_SEQ_SECONDS, pools=pools)
    val_ds = RNNoise2Dataset(RNN2_VAL_SEQ, RNN2_SEQ_SECONDS, deterministic=True, seed=7, pools=pools)
    train_loader = DataLoader(train_ds, batch_size=RNN2_BATCH, num_workers=RNN2_WORKERS,
                              persistent_workers=True, prefetch_factor=4, drop_last=True,
                              pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=RNN2_BATCH, num_workers=2,
                            persistent_workers=True, pin_memory=True)

    model = RNNoise2(cond_size=RNN2_COND_SIZE, gru_size=RNN2_GRU_SIZE).to(device)
    feat = FeatureBatchGPU().to(device)
    sizes = {"cond_size": RNN2_COND_SIZE, "gru_size": RNN2_GRU_SIZE}
    lr, end_epoch = RNN2_LR, RNN2_EPOCHS
    if init_state is not None:
        if RNNoise2.sizes_from_state(init_state) != sizes:
            raise SystemExit(f"{args.init}: inny rozmiar sieci niż w train_config.py")
        model.load_state_dict(init_state)
        lr, end_epoch = RNN2_FINETUNE_LR, RNN2_FINETUNE_EPOCHS
        print(f"Dotrenowanie od {args.init}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.8, 0.98), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: 1.0 / (1.0 + RNN2_LR_DECAY * step))
    # Średnia krocząca wag: zapisywany model to średnia z ostatnich ~1/(1−decay)
    # kroków, a nie migawka z jednego, losowo lepszego lub gorszego kroku.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(RNN2_EMA_DECAY))
    start_epoch, best = 0, float("inf")

    ckpt = None
    if not (args.fresh or args.init) and os.path.exists(RNN2_CHECKPOINT):
        ckpt = torch.load(RNN2_CHECKPOINT, map_location="cpu", weights_only=False)
        if ckpt.get("version") != RNN2_VERSION or ckpt.get("model_kwargs") != sizes:
            raise SystemExit(
                f"{RNN2_CHECKPOINT} jest z innej wersji treningu (v{ckpt.get('version')}, "
                f"teraz v{RNN2_VERSION}).\nUruchom z --fresh albo --init <wagi.pth>.")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"], ckpt.get("best", float("inf"))
        end_epoch = ckpt.get("end_epoch", end_epoch)
        print(f"Wznawiam od epoki {start_epoch + 1}/{end_epoch}, rekord val {best:.5f}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params / 1e6:.2f} M wag, sekwencje {RNN2_SEQ_SECONDS} s, batch {RNN2_BATCH}, "
          f"{RNN2_SEQ_PER_EPOCH} sekwencji/epokę, lr {lr:g}, EMA {RNN2_EMA_DECAY}\n")

    def checkpoint(epoch):
        save_atomic({
            "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "end_epoch": end_epoch, "best": best,
            "version": RNN2_VERSION, "model_kwargs": sizes,
        }, RNN2_CHECKPOINT)

    states = None
    for epoch in range(start_epoch, end_epoch):
        model.train()
        run_g = run_v = 0.0
        bar = tqdm(train_loader, desc=f"Epoka {epoch + 1}/{end_epoch}", unit="batch")
        for i, batch in enumerate(bar):
            features, target, mask, vad = prepare_batch(feat, batch, device)
            pred_gain, pred_vad, states = model(features, states)
            states = [s.detach() for s in states]
            loss, gl, vl = rnnoise_loss(pred_gain, pred_vad, target, mask, vad)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.update_parameters(model)
            run_g += gl.item()
            run_v += vl.item()
            bar.set_postfix(gain=f"{run_g / (i + 1):.5f}", vad=f"{run_v / (i + 1):.4f}",
                            lr=f"{scheduler.get_last_lr()[0]:.2e}")
            if (i + 1) % SAVE_EVERY_BATCHES == 0:
                checkpoint(epoch)

        val, noise_db, speech_db = validate(ema.module, feat, val_loader, device)
        print(f"Epoka {epoch + 1}: val (EMA) {val:.5f} | gain w hałasie {noise_db:+.1f} dB "
              f"(cel ≤ −20) | gain mowy {speech_db:+.2f} dB (cel ≈ 0)")
        if val < best:
            best = val
            save_atomic(ema.module.state_dict(), RNN2_BEST)
            print(f"  → nowy rekord, zapisano {RNN2_BEST}")
        checkpoint(epoch + 1)

    print(f"Koniec. Najlepszy val {best:.5f} → {RNN2_BEST}")


if __name__ == "__main__":
    main()
