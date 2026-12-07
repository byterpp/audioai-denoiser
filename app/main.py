"""Punkt wejścia aplikacji AudioAI Denoiser."""
import os

# Sieć liczy jedną ramkę 10 ms naraz — operacje są za małe, żeby dzielić je na
# wątki. Wiele wątków BLAS/OpenMP tylko krąży w pętli oczekiwania (zmierzone:
# 800% jednego rdzenia zamiast 6%). Muszą być ustawione PRZED importem torch/numpy.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from app.audio_engine import AudioEngine
from app.gui import App
from app.inference import DenoiserEngine


def main():
    denoiser = DenoiserEngine()
    engine = AudioEngine(denoiser)
    app = App(denoiser, engine)
    app.mainloop()


if __name__ == "__main__":
    main()
