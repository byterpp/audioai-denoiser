# AudioAI Denoiser

Real-time noise suppression for a desktop microphone: keyboard, mouse clicks, fans, room noise and reverb
are removed before the voice goes to Discord or any other voice chat.

It is a from-scratch PyTorch re-implementation of the [RNNoise](https://github.com/xiph/rnnoise) approach
(Valin, 2018), adapted to 16 kHz and **trained from scratch on my own data pipeline**, with a streaming
audio engine, a GUI and an evaluation protocol on speakers and noises never seen in training.
It runs at about 9% of one CPU core (real-time factor 0.09) with 20 ms algorithmic latency.

> **Status: early work in progress.** This is my engineering thesis. The code is here; trained weights
> and training data are not published yet. Code comments and the GUI are in Polish.

## Results

20 test clips per scenario, built from LibriSpeech speakers and noise files that were held out of training.
SI-SDR in dB (higher is better). "RNNoise (xiph)" is the original 48 kHz library run on the same clips.

| scenario | input | RNNoise (xiph) | **this system** | network only | oracle* |
|---|---|---|---|---|---|
| speech + keyboard | 12.7 | 14.4 | **16.9** | 19.2 | 19.9 |
| speech + background | 8.8 | 11.9 | **13.4** | 14.1 | 15.1 |
| speech + background + keyboard | 2.3 | 10.3 | **11.5** | 11.9 | 12.9 |

Noise left during pauses, in dB relative to the input (lower is better):

| scenario | RNNoise (xiph) | **this system** |
|---|---|---|
| speech + keyboard | −39.9 | **−40.9** |
| speech + background | −33.0 | **−34.6** |
| speech + background + keyboard | −33.1 | **−33.1** |
| noise only | −26.9 | **−39.7** |

Speech loss is similar to or lower than the original (−1.1 to −2.2 dB vs −1.1 to −2.4 dB), and STOI is equal or
higher in every scenario. Full tables with STOI, speech level, noise under speech and real-time factor:
[`results/ablation_strength1.md`](results/ablation_strength1.md) and, at the stronger app default,
[`results/ablation_strength2.md`](results/ablation_strength2.md).

**Read with care:**
- The test clips come from the same mixing pipeline as the training data (held-out speakers and noise
  files, but the same kinds of mixtures). The original RNNoise was trained on different data, so this is a
  home-field comparison. A listening test is planned.
- \*The oracle (ideal gains computed from the clean signal) goes through the same post-processing as the
  model, so it is not the true ceiling of the method. Measuring it without post-processing is on the list.
- The output band ends at 8 kHz (16 kHz sampling). A deliberate trade-off, described below.

### What the ablation shows

Every post-processing step after the network was switched off one at a time:

- **VAD-driven pause suppression** (my addition, not in RNNoise) removes 3–5 dB more noise in pauses at no
  cost to speech.
- **Energy-jump compensation** helps both clarity and pauses.
- The **pitch filter** and the **0.6 gain-decay floor** inherited from RNNoise *lower* the objective scores
  here: the network alone reaches higher SI-SDR in every scenario (19.2 vs 16.9 dB with keyboard), and without
  the decay floor 4–11 dB less noise is left in pauses. Both may still sound better, since they protect
  harmonics and word endings, which SI-SDR doesn't measure. The listening test will decide whether they stay.

## How it works

```
mic ─► WASAPI ─► resample to 16 kHz ─► 10 ms frames ─► 90 Hz high-pass ─► window + FFT ─► 49 features
    ─► network (conv, conv, GRU×3) ─► 24 band gains + voice activity
    ─► pitch filter ─► gain smoothing ─► strength exponent (stronger in pauses)
    ─► interpolate to FFT bins ─► IFFT + overlap-add ─► resample to 48 kHz ─► virtual cable ─► Discord
```

- **Features:** 24 cepstral coefficients of band energies, 24 pitch-correlation coefficients and the pitch period.
- **Network:** Conv1d(49→128) → Conv1d(128→384) → 3 × GRU(384), concatenated into 24 sigmoid band gains
  plus a voice-activity output; about 2.9 M parameters. The two convolutions give 10 ms of look-ahead.
- **Output:** the network predicts *gains* per frequency band (0 = remove, 1 = keep), not audio, so it cannot
  invent sounds. Analysis and synthesis use a Vorbis window, which reconstructs the signal exactly when all gains are 1
  (verified to 1e-12).
- **Loss:** RNNoise's perceptual loss (gains compared after a 0.25 power, speech frames weighted 6×), which
  pushes noise to near zero instead of just turning it down.

## What is mine and what comes from RNNoise

The method (band gains, network structure, loss, feature definitions, post-processing) follows RNNoise 0.2.
Everything is re-implemented in Python/PyTorch, and no original weights are used. My own work:

- adaptation to 16 kHz, including fixes found by measurement: int16 energy scaling (the network input was
  saturated without it), a 90 Hz Butterworth high-pass instead of the 48 kHz DC blocker, and a new pitch estimator;
- the data pipeline: 251 speakers (LibriSpeech, CMU Arctic, LJSpeech), DNS / FSD50K / ESC-50 noise filtered for human
  voices, keyboard-heavy mixing for the desk use case, synthetic reverb, a deterministic train/test split;
- GPU feature extraction for training (matches the numpy path to 3e-4) and the streaming session for live use;
- VAD-driven pause suppression and the strength slider as a gain exponent;
- the evaluation (`benchmark.py`, `ablation.py`): held-out data, oracle, several metrics, comparison with the
  original library;
- the audio engine (threads, WASAPI, streaming 48↔16 kHz resampler, buffering) and the GUI.

**Why 16 kHz:** the main speech corpora are 16 kHz, it is 3× less computation than 48 kHz, and at a 320-sample
window the FFT bins are 50 Hz apart, exactly as in the 48 kHz original, so the band layout carries over unchanged
up to 7 kHz. The cost is the 8 kHz output band.

## Running it

```bash
pip install -r requirements.txt          # for an NVIDIA GPU: install_cuda_pytorch.bat

# training data goes to ./data (or set AUDIOAI_ROOT): LJSpeech, CMU Arctic, ESC-50, FSD50K
python scripts/prepare_fresh_training.py
python scripts/record_samples.py keyboard   # optional: your own room / keyboard / mouse / voice

python train_rnnoise2.py --fresh         # ~4.5 h on an RTX 4070 Super, < 2 GB VRAM
python benchmark.py --n 20               # evaluation on held-out speakers and noises
python ablation.py --n 20                # the post-processing ablation above
python run_gui.py                        # live app; route output to a virtual cable (e.g. VB-Cable)
```

LibriSpeech `train-clean-100` and the DNS Challenge noise set are downloaded separately, into
`data/cleanvoice/train-clean-100/LibriSpeech/train-clean-100/` and `data/noise/`. Every folder can be
overridden with an environment variable; they are listed at the top of `rnnoise2_data.py`.

## Repository layout

| file | role |
|---|---|
| `rnnoise2_dsp.py` | constants, band layout, windows, high-pass, pitch estimation |
| `rnnoise2_features.py` | features: streaming (numpy) and batched on GPU (torch) |
| `rnnoise2_model.py` | network, real-time session, oracle |
| `rnnoise2_data.py` | on-the-fly training/test mixture generator |
| `train_rnnoise2.py`, `train_config.py` | training (AdamW, EMA weights, 20 s sequences) |
| `benchmark.py`, `ablation.py` | evaluation and ablation |
| `app/` | audio engine, inference, GUI |
| `scripts/` | dataset download, recording own samples |
| `results/` | ablation results |

## Roadmap

- listening test (MUSHRA-style), the true oracle ceiling, PESQ;
- end-to-end latency measurement;
- results before and after adding my own recordings;
- releasing the trained weights;
- a virtual audio driver instead of a third-party cable.

## Credits and licenses

Based on the RNNoise method by Jean-Marc Valin (Xiph.Org, BSD-3-Clause). See [`NOTICE`](NOTICE).
J.-M. Valin, *A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement*, IEEE MMSP 2018.

Code: BSD-3-Clause ([`LICENSE`](LICENSE)). Some training datasets (parts of FSD50K and ESC-50) are licensed
for non-commercial use only, so models trained with them are for non-commercial use as well.
