@echo off
cd /d %~dp0
title BolaBoard Simple
py -m pip install -r requirements.txt
py main.py
pause
