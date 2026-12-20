@echo off
rem DSNA 3D brain viewer. Double-click, or drop a .pt / .npz file onto this.
title DSNA brain viewer
cd /d "%~dp0"
python brain.py %*
if errorlevel 1 pause
