@REM SPDX-FileCopyrightText: 2026 APEX
@REM SPDX-License-Identifier: MIT
@echo off
call "%~dp0v14_python.cmd" --trial A --check-only %*
exit /b %errorlevel%
