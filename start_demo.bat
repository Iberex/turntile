@echo off
rem Double-click this file to start the demo.
cd /d "%~dp0"
venv\Scripts\python.exe web_demo.py
if errorlevel 1 pause
