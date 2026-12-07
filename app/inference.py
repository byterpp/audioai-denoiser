"""Warstwa AI: wczytuje wagi RNNoise2 i daje każdemu torowi audio własną sesję.

RNNoise2 (rnnoise2_model.py) — RNNoise 0.2 przeniesiony na 16 kHz:
sploty + 3×GRU, 24 pasma ERB, 10 ms wyprzedzenia.
"""
import os
import sys
import threading

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rnnoise2_model import RNNoise2, RNNoise2Session   # noqa: E402

torch.set_num_threads(1)   # patrz app/main.py: małe operacje na wielu wątkach = 8× więcej CPU

SAMPLE_RATE = 16000
# Siła = wykładnik gainu (g**s). 1 = surowa sieć, 2 = dwa razy więcej dB tłumienia.
DEFAULT_STRENGTH = 1.0
STRENGTH_RANGE = (0.5, 3.0)


def available_backends():
    """CPU pierwszy: sieć liczy jedną ramkę 10 ms naraz, a na GPU każda ramka
    czeka na synchronizację z kartą — wolniej i mniej równo niż na CPU."""
    backends = ["CPU"]
    if torch.cuda.is_available():
        backends.append("CUDA")
    return backends


def _make_torch_device(backend_name):
    return torch.device("cuda" if backend_name == "CUDA" else "cpu")


def unwrap_state_dict(state):
    """Surowy state_dict albo pełny checkpoint z treningu (`model`/`optimizer`)."""
    if not isinstance(state, dict) or not state:
        raise ValueError("Nierozpoznany format wag — to nie jest model tej aplikacji.")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    return state


def is_rnnoise2(state_dict):
    return "conv1.weight" in state_dict and "gru1.weight_hh_l0" in state_dict


class DenoiserEngine:
    """Współdzielony przez wszystkie tory audio, dlatego wnioskowanie chroni blokada."""

    def __init__(self):
        self.model = None
        self.backend = "CPU"
        self.weights_path = None
        self.strength = DEFAULT_STRENGTH
        self.output_gain = 1.0
        self._lock = threading.Lock()

    strength_range = STRENGTH_RANGE

    @property
    def ready(self):
        return self.model is not None

    @property
    def block_multiple(self):
        return RNNoise2.hop

    @property
    def algorithmic_latency(self):
        return RNNoise2Session.latency

    def load_weights(self, path):
        state = unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        if not is_rnnoise2(state):
            raise ValueError("To nie są wagi RNNoise2 (train_rnnoise2.py).")
        model = RNNoise2(**RNNoise2.sizes_from_state(state))
        model.load_state_dict(state)
        model.eval()
        with self._lock:
            self.model = model.to(_make_torch_device(self.backend))
            self.weights_path = path
            self.strength = DEFAULT_STRENGTH

    def set_backend(self, backend_name):
        with self._lock:
            if self.model is not None:
                self.model.to(_make_torch_device(backend_name))
            self.backend = backend_name

    def device(self):
        return _make_torch_device(self.backend)

    def new_session(self):
        """Nowy, niezależny stan strumienia dla jednego toru audio."""
        with self._lock:
            return SessionAdapter(self, RNNoise2Session(self.model, device=self.device()))


class SessionAdapter:
    """Tor audio: paczki dowolnej długości → ramki 10 ms → sieć → paczki."""

    def __init__(self, engine, session):
        self.engine = engine
        self.session = session

    @property
    def speech_ratio(self):
        return self.session.last_speech_ratio

    def process(self, samples: np.ndarray) -> np.ndarray:
        with self.engine._lock, torch.no_grad():
            return self.session.process(samples, strength=self.engine.strength)

    def reset(self):
        self.session.reset()
