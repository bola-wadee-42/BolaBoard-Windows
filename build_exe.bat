@echo off
REM Build BolaDictation.exe and put a shortcut on the Desktop.
cd /d %~dp0
py -m pip install -r requirements.txt
py -m pip install pyinstaller
py -m PyInstaller --noconfirm --onedir --name BolaDictation --add-data "settings.json;." main.py
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\BolaDictation.lnk'); $s.TargetPath='%~dp0dist\BolaDictation\BolaDictation.exe'; $s.WorkingDirectory='%~dp0dist\BolaDictation'; $s.Save()"
echo.
echo Done. Shortcut "BolaDictation" is on your Desktop.
pause
