@echo off
REM Nowy trening RNNoise2 od epoki 0 (stare wagi trafiają do archiwum)
cd /d "%~dp0"
call venv\Scripts\activate.bat
python train_rnnoise2.py --fresh
pause
