@echo off
echo ========================================
echo 重启 Deep Research System
echo ========================================
echo.

echo 1. 停止所有旧的 app.py 进程...
taskkill /F /FI "WINDOWTITLE eq app.py" 2>nul
taskkill /F /FI "IMAGENAME eq python.exe" /FI "MEMUSAGE gt 100000" 2>nul
timeout /t 2 /nobreak >nul

echo 2. 清除 Python 缓存...
for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
del /s /q *.pyc 2>nul

echo 3. 重新启动应用...
echo.
echo ========================================
echo 应用正在启动...
echo 请访问: http://localhost:7860
echo 按 Ctrl+C 停止应用
echo ========================================
echo.

python app.py

pause

