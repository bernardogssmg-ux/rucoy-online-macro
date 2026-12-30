@echo off
cd /d "%~dp0"
python "%~dp0macro.py"
if errorlevel 1 pause
