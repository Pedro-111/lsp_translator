@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM Cambiar al directorio del script
cd /d "%~dp0"

REM Establecer PYTHONPATH
set PYTHONPATH=%CD%;%PYTHONPATH%

echo =========================================
echo LSP TRANSLATOR - Menu Principal
echo =========================================
echo.
echo 1) Grabar nuevas senas
echo 2) Entrenar modelo
echo 3) Iniciar API
echo 4) Hacer prediccion
echo 0) Salir
echo.
set /p option="Selecciona una opcion: "

if "%option%"=="1" (
    echo.
    echo Iniciando captura...
    python src/capture/recorder.py
) else if "%option%"=="2" (
    echo.
    echo Entrenando modelo...
    python src/training/train.py
) else if "%option%"=="3" (
    echo.
    echo Iniciando API en http://localhost:8000
    echo Abre tu navegador en: http://localhost:8000/docs
    python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
) else if "%option%"=="0" (
    echo Adios!
    exit /b 0
) else (
    echo Opcion invalida
)

pause