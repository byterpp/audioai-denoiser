# Ablacja postprocessingu RNNoise2

Wagi: `denoiser_rnnoise2_best.pth`, 20 klipów/scenariusz, siła 2, dane spoza treningu. Czas: 55 s.


## mowa+klawiatura

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +12.69 | +0.94 | +0.32 | -0.08 | +0.00 | — |
| oracle | +19.91 | +0.99 | -0.93 | -10.00 | -43.20 | 0.026 |
| RNNoise xiph (48 kHz) | +14.37 | +0.97 | -2.00 | -9.11 | -39.94 | 0.039 |
| pełny system | +16.59 | +0.97 | -2.86 | -11.83 | -50.03 | 0.074 |
| bez filtra tonu | +18.45 | +0.97 | -2.81 | -11.85 | -50.00 | 0.074 |
| bez opadania 0,6 | +16.58 | +0.97 | -2.89 | -11.87 | -65.39 | 0.074 |
| bez kompensacji skoku | +16.53 | +0.96 | -2.84 | -11.43 | -48.28 | 0.074 |
| bez wzmocnienia pauz (VAD) | +16.62 | +0.97 | -2.85 | -11.82 | -46.42 | 0.075 |
| sama sieć | +18.49 | +0.97 | -2.83 | -11.87 | -58.63 | 0.075 |

## mowa+tło

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +8.80 | +0.91 | +0.50 | -0.14 | +0.00 | — |
| oracle | +15.14 | +0.98 | -0.64 | -7.31 | -42.20 | 0.026 |
| RNNoise xiph (48 kHz) | +11.92 | +0.94 | -1.13 | -5.27 | -32.99 | 0.039 |
| pełny system | +13.17 | +0.94 | -2.26 | -8.02 | -42.71 | 0.074 |
| bez filtra tonu | +13.77 | +0.94 | -2.21 | -8.00 | -42.63 | 0.074 |
| bez opadania 0,6 | +13.16 | +0.94 | -2.28 | -8.03 | -50.13 | 0.074 |
| bez kompensacji skoku | +13.17 | +0.94 | -2.26 | -8.00 | -43.89 | 0.074 |
| bez wzmocnienia pauz (VAD) | +13.17 | +0.94 | -2.26 | -8.01 | -39.66 | 0.075 |
| sama sieć | +13.76 | +0.94 | -2.22 | -8.00 | -46.06 | 0.075 |

## mowa+tło+klawiatura

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | +2.25 | +0.82 | +0.19 | -0.07 | +0.00 | — |
| oracle | +12.88 | +0.97 | -1.16 | -10.26 | -45.00 | 0.026 |
| RNNoise xiph (48 kHz) | +10.28 | +0.91 | -2.40 | -9.95 | -33.10 | 0.039 |
| pełny system | +11.33 | +0.90 | -3.57 | -12.70 | -41.95 | 0.074 |
| bez filtra tonu | +11.69 | +0.90 | -3.52 | -12.60 | -41.78 | 0.074 |
| bez opadania 0,6 | +11.33 | +0.90 | -3.58 | -12.74 | -49.08 | 0.074 |
| bez kompensacji skoku | +11.23 | +0.90 | -3.53 | -12.28 | -46.19 | 0.074 |
| bez wzmocnienia pauz (VAD) | +11.34 | +0.90 | -3.55 | -12.69 | -38.71 | 0.075 |
| sama sieć | +11.69 | +0.90 | -3.53 | -12.63 | -43.40 | 0.075 |

## sam hałas

| tor | SI-SDR | STOI | mowa | hał.mowa | hał.pauza | RTF |
|---|---|---|---|---|---|---|
| bez przetwarzania | — | — | — | — | +0.00 | — |
| oracle | — | — | — | — | -64.56 | 0.026 |
| RNNoise xiph (48 kHz) | — | — | — | — | -26.87 | 0.039 |
| pełny system | — | — | — | — | -49.28 | 0.074 |
| bez filtra tonu | — | — | — | — | -49.62 | 0.074 |
| bez opadania 0,6 | — | — | — | — | -52.16 | 0.074 |
| bez kompensacji skoku | — | — | — | — | -50.41 | 0.074 |
| bez wzmocnienia pauz (VAD) | — | — | — | — | -44.73 | 0.075 |
| sama sieć | — | — | — | — | -46.42 | 0.075 |

SI-SDR, STOI, PESQ, mowa: wyżej = lepiej (mowa 0 dB = nietknięta). hał.mowa i hał.pauza: niżej = lepiej. RTF = czas liczenia / długość audio (1 rdzeń; < 1 = szybciej niż czas rzeczywisty).
