# Ablacja postprocessingu RNNoise2

Wagi: `denoiser_rnnoise2_best.pth`, 20 klipów/scenariusz, siła 1,0, dane spoza treningu. Czas: 64 s.


## mowa+klawiatura

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +12.69 | +0.94 | +0.32 | -0.08 | +0.00 | — |
| oracle | +19.91 | +0.99 | -0.93 | -10.00 | -43.20 | 0.030 |
| RNNoise xiph (48 kHz) | +14.37 | +0.97 | -2.00 | -9.11 | -39.94 | 0.042 |
| pełny system | +16.89 | +0.97 | -1.66 | -10.09 | -40.88 | 0.089 |
| bez filtra tonu | +19.14 | +0.97 | -1.61 | -10.02 | -40.71 | 0.087 |
| bez opadania 0,6 | +16.91 | +0.97 | -1.69 | -10.16 | -51.86 | 0.089 |
| bez kompensacji skoku | +16.48 | +0.97 | -1.63 | -8.95 | -33.89 | 0.089 |
| bez wzmocnienia pauz (VAD) | +16.90 | +0.97 | -1.65 | -10.06 | -37.45 | 0.090 |
| sama sieć | +19.20 | +0.97 | -1.62 | -10.07 | -46.23 | 0.086 |

## mowa+tło

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +8.80 | +0.91 | +0.50 | -0.14 | +0.00 | — |
| oracle | +15.14 | +0.98 | -0.64 | -7.31 | -42.20 | 0.030 |
| RNNoise xiph (48 kHz) | +11.92 | +0.94 | -1.13 | -5.27 | -32.99 | 0.042 |
| pełny system | +13.44 | +0.95 | -1.08 | -6.46 | -34.55 | 0.089 |
| bez filtra tonu | +14.06 | +0.94 | -1.03 | -6.38 | -34.35 | 0.087 |
| bez opadania 0,6 | +13.47 | +0.95 | -1.10 | -6.52 | -40.65 | 0.089 |
| bez kompensacji skoku | +13.43 | +0.95 | -1.07 | -6.38 | -33.44 | 0.089 |
| bez wzmocnienia pauz (VAD) | +13.43 | +0.95 | -1.08 | -6.45 | -31.40 | 0.090 |
| sama sieć | +14.09 | +0.95 | -1.04 | -6.43 | -36.73 | 0.086 |

## mowa+tło+klawiatura

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +2.25 | +0.82 | +0.19 | -0.07 | +0.00 | — |
| oracle | +12.88 | +0.97 | -1.16 | -10.26 | -45.00 | 0.030 |
| RNNoise xiph (48 kHz) | +10.28 | +0.91 | -2.40 | -9.95 | -33.10 | 0.042 |
| pełny system | +11.52 | +0.92 | -2.15 | -10.51 | -33.14 | 0.089 |
| bez filtra tonu | +11.88 | +0.92 | -2.08 | -10.41 | -32.90 | 0.087 |
| bez opadania 0,6 | +11.57 | +0.92 | -2.16 | -10.58 | -36.75 | 0.089 |
| bez kompensacji skoku | +10.87 | +0.91 | -2.09 | -9.18 | -33.09 | 0.089 |
| bez wzmocnienia pauz (VAD) | +11.51 | +0.92 | -2.13 | -10.49 | -29.88 | 0.090 |
| sama sieć | +11.93 | +0.92 | -2.08 | -10.46 | -32.36 | 0.086 |

## sam hałas

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | — | — | — | — | +0.00 | — |
| oracle | — | — | — | — | -64.56 | 0.030 |
| RNNoise xiph (48 kHz) | — | — | — | — | -26.87 | 0.042 |
| pełny system | — | — | — | — | -39.66 | 0.089 |
| bez filtra tonu | — | — | — | — | -39.64 | 0.087 |
| bez opadania 0,6 | — | — | — | — | -40.92 | 0.089 |
| bez kompensacji skoku | — | — | — | — | -38.54 | 0.089 |
| bez wzmocnienia pauz (VAD) | — | — | — | — | -35.00 | 0.090 |
| sama sieć | — | — | — | — | -35.85 | 0.086 |

SI-SDR, STOI, PESQ, mowa: wyżej = lepiej (mowa 0 dB = nietknięta). hał.mowa i hał.pauza: niżej = lepiej. RTF = czas liczenia / długość audio (1 rdzeń; < 1 = szybciej niż czas rzeczywisty).
