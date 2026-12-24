@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Lens Generator
rem A launch from PowerShell 7 can carry incompatible module paths into Windows PowerShell.
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
set "prepare="
if /i "%~1"=="--prepare" set "prepare=-PrepareOnly"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0engine\bootstrap.ps1" %prepare%
if errorlevel 1 (
  echo.
  echo Start failed. Check the message above and DEPENDENCIES.md.
  pause
  exit /b 1
)
