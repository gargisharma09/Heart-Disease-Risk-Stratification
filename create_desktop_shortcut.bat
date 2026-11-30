@echo off
cd /d "%~dp0"
echo Creating Desktop shortcut for CardioStrat Dashboard...

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$ws = New-Object -ComObject WScript.Shell; " ^
    "$desk = [System.Environment]::GetFolderPath('Desktop'); " ^
    "$s = $ws.CreateShortcut(\"$desk\CardioStrat AI Dashboard.lnk\"); " ^
    "$s.TargetPath = 'wscript.exe'; " ^
    "$s.Arguments = '\"%~dp0launch_silent.vbs\"'; " ^
    "$s.WorkingDirectory = '%~dp0'; " ^
    "$s.IconLocation = '%SystemRoot%\System32\SHELL32.dll,23'; " ^
    "$s.Description = 'CardioStrat Clinical Diagnostic AI Command Center'; " ^
    "$s.Save()"

if %errorlevel% equ 0 (
    echo [SUCCESS] Desktop shortcut 'CardioStrat AI Dashboard' created on your Desktop!
    echo You can now launch your clinical dashboard with 1-click anytime directly from your desktop.
) else (
    echo [ERROR] Failed to create desktop shortcut.
)
pause
