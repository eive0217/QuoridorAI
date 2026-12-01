@echo off
setlocal
cd /d "%~dp0"

if not exist "models\mini_quoridor_rl_v3_last.pth" (
    echo ERROR: Trained model not found at models\mini_quoridor_rl_v3_last.pth
    echo Copy the trained .pth file from your Mac into the Windows project's models folder.
    pause
    exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.11 or 3.12 and add it to PATH.
    pause
    exit /b 1
)

python -m pip install -r requirements.txt
if errorlevel 1 goto :fail

python -m pip install pyinstaller
if errorlevel 1 goto :fail

python -m PyInstaller --noconfirm --clean --onedir --windowed --name MiniQuoridor --add-data "models\mini_quoridor_rl_v3_last.pth;models" main.py
if errorlevel 1 goto :fail

if not exist "dist\MiniQuoridor\MiniQuoridor.exe" goto :fail

powershell -NoProfile -Command "Compress-Archive -Path 'dist\MiniQuoridor' -DestinationPath 'dist\MiniQuoridor-Windows.zip' -Force"
if errorlevel 1 goto :fail

echo.
echo SUCCESS: dist\MiniQuoridor-Windows.zip
echo Test dist\MiniQuoridor\MiniQuoridor.exe locally before sharing.
pause
exit /b 0

:fail
echo.
echo Build failed. Review the error messages above.
pause
exit /b 1
