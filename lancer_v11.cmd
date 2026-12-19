@REM SPDX-FileCopyrightText: 2026 APEX
@REM SPDX-License-Identifier: MIT
@echo off
call "%~dp0python_ocr.cmd" --version v11 --require-group-disjoint --require-all-images --fresh-start %*
exit /b %errorlevel%
