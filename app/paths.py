"""Ścieżki do zasobów działające zarówno w trybie deweloperskim,
jak i po spakowaniu do .exe przez PyInstaller (sys._MEIPASS)."""
import os
import sys

WEIGHTS_NAME = "denoiser_rnnoise2_best.pth"


def project_root():
    if hasattr(sys, "_MEIPASS"):
        # Po kompilacji PyInstaller rozpakowuje zasoby do katalogu tymczasowego
        return sys._MEIPASS
    # W trybie deweloperskim: katalog nadrzędny pakietu app/
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_path(*relative):
    return os.path.join(project_root(), *relative)


def default_weights_path():
    """Domyślne wagi: najpierw obok pliku .exe (łatwa podmiana modelu przez
    użytkownika), potem te wbudowane w paczkę."""
    candidates = []
    if hasattr(sys, "_MEIPASS"):
        candidates.append(os.path.join(os.path.dirname(sys.executable), WEIGHTS_NAME))
    candidates.append(resource_path(WEIGHTS_NAME))
    return next((p for p in candidates if os.path.exists(p)), None)
