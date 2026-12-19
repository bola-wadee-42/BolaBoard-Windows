@echo off
REM Build BolaBoard.exe and put a shortcut on the Desktop.
cd /d %~dp0
py -m pip install -r requirements.txt
py -m pip install pyinstaller
py -m PyInstaller --noconfirm --onedir --name BolaBoard --add-data "settings.json;." main.py
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\BolaBoard.lnk'); $s.TargetPath='%~dp0dist\BolaBoard\BolaBoard.exe'; $s.WorkingDirectory='%~dp0dist\BolaBoard'; $s.Save()"
echo.
echo Done. Shortcut "BolaBoard" is on your Desktop.
pause
