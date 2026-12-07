"""Uruchamia GUI. To jest też plik docelowy dla PyInstallera:

pyinstaller --onefile --noconsole --name AudioAI ^
    --add-data "denoiser_rnnoise2_best.pth;." ^
    --collect-all customtkinter ^
    --hidden-import scipy.signal ^
    run_gui.py

scipy.signal jest potrzebne do przeliczania częstotliwości próbkowania
(app/audio_engine.py) i filtra górnoprzepustowego (rnnoise2_dsp.py).
"""
from app.main import main

if __name__ == "__main__":
    main()
