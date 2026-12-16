@REM SPDX-FileCopyrightText: 2026 APEX
@REM SPDX-License-Identifier: MIT
@echo off
setlocal
set "OCR_SEMANTIC_ENV=%~dp0..\.venv-v13-cpu"
set "OCR_PYTHON=%OCR_SEMANTIC_ENV%\Scripts\python.exe"
if defined HAUSA_SEMANTIC_PYTHON (
  set "OCR_PYTHON=%HAUSA_SEMANTIC_PYTHON%"
  goto launch
)

if exist "%OCR_PYTHON%" goto check_cpu
set "OCR_BOOTSTRAP=%~dp0..\.venv-hausa\Scripts\python.exe"
if defined HAUSA_PYTHON set "OCR_BOOTSTRAP=%HAUSA_PYTHON%"
if not exist "%OCR_BOOTSTRAP%" set "OCR_BOOTSTRAP=python"
"%OCR_BOOTSTRAP%" -m venv "%OCR_SEMANTIC_ENV%"
if errorlevel 1 exit /b 1

:check_cpu
"%OCR_PYTHON%" -c "import torch; from PIL import Image; assert torch.__version__.split('+', 1)[0] == '2.15.0'" 2>nul
if errorlevel 1 (
  "%OCR_PYTHON%" -m pip install --only-binary=:all: setuptools==84.2.1 Pillow==13.0.0
  if errorlevel 1 exit /b 1
  "%OCR_PYTHON%" -m pip install --only-binary=:all: torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 exit /b 1
)

:launch
if not exist "%OCR_PYTHON%" (
  echo Python de preparation V13 introuvable. Verifier HAUSA_SEMANTIC_PYTHON.
  exit /b 1
)
"%OCR_PYTHON%" -X utf8 -u "%~dp0prepare_v13_semantics.py" --install-deps %*
exit /b %errorlevel%
