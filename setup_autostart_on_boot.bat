@echo off
cd /d "%~dp0"
echo ======================================================================
echo  Configure CardioStrat Dashboard 24/7 Windows Background Startup
echo ======================================================================
echo.
echo Choose an option:
echo  [1] Enable: Auto-start dashboard in background when Windows turns on
echo  [2] Disable: Remove from Windows Startup
echo.
set /p opt="Enter choice (1 or 2): "

set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "LINK_PATH=%STARTUP_DIR%\CardioStrat_AutoStart.lnk"

if "%opt%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
        "$ws = New-Object -ComObject WScript.Shell; " ^
        "$s = $ws.CreateShortcut('%LINK_PATH%'); " ^
        "$s.TargetPath = 'wscript.exe'; " ^
        "$s.Arguments = '\"%~dp0launch_silent.vbs\"'; " ^
        "$s.WorkingDirectory = '%~dp0'; " ^
        "$s.Description = 'CardioStrat Background Server'; " ^
        "$s.Save()"
    echo.
    echo [SUCCESS] Auto-start enabled! The dashboard will run silently in background on boot.
    echo You can always access it anytime at: http://localhost:8501
) else if "%opt%"=="2" (
    if exist "%LINK_PATH%" (
        del /f /q "%LINK_PATH%"
        echo.
        echo [SUCCESS] Auto-start disabled and removed from Startup.
    ) else (
        echo.
        echo [INFO] Auto-start shortcut was not found in Startup.
    )
) else (
    echo Invalid choice.
)

echo.
pause
