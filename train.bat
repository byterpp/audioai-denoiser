@echo off
REM Trening RNNoise2: bez argumentów wznawia, albo np. train.bat --fresh / --init plik.pth
cd /d "%~dp0"
call venv\Scripts\activate.bat
python train_rnnoise2.py %*
pause
