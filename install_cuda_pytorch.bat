@echo off
REM PyTorch z CUDA dla NVIDIA — wymusza przeinstalowanie (stary CPU/DirectML blokuje upgrade)
cd /d "%~dp0"
call venv\Scripts\activate.bat
pip uninstall -y torch torchvision torchaudio torch-directml
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'brak GPU')"
pause
