@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYCMD=%USERPROFILE%\miniconda3\envs\super\python.exe"
if not exist "%PYCMD%" set "PYCMD=python"
"%PYCMD%" app.py
if errorlevel 1 pause
