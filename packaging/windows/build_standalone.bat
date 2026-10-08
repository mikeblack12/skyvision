@echo off
rem Build a fully standalone SkyVision executable (Python and all libraries inside).
rem Run from anywhere on a Windows 10/11 x64 machine with internet access:
rem     packaging\windows\build_standalone.bat
rem Output: dist\standalone\skyvision-standalone.exe  (about 60-90 MB)
setlocal
cd /d "%~dp0\..\.."

where py >nul 2>nul
if errorlevel 1 (
  echo Python is required to BUILD the standalone exe ^(not to run it^).
  echo Install it with:  winget install Python.Python.3.12
  exit /b 1
)

if not exist .build-venv (
  py -3.12 -m venv .build-venv 2>nul || py -3 -m venv .build-venv || exit /b 1
)
call .build-venv\Scripts\activate.bat || exit /b 1

python -m pip install --disable-pip-version-check --upgrade pip || exit /b 1
python -m pip install --disable-pip-version-check -r requirements-runtime.txt "pyinstaller>=6.6,<7" || exit /b 1

echo.
echo === Testing the sources before packaging
python -m skyvision selftest -q || exit /b 1

echo.
echo === Packaging
pyinstaller --noconfirm --clean --distpath dist\standalone --workpath build\pyinstaller packaging\windows\skyvision.spec || exit /b 1

echo.
echo === Testing the packaged exe
dist\standalone\skyvision-standalone.exe selftest -q || exit /b 1
dist\standalone\skyvision-standalone.exe info

echo.
echo Done: dist\standalone\skyvision-standalone.exe
endlocal
