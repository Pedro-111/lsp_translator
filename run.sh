#!/bin/bash

# Asegurar que estamos en el directorio correcto
cd "$(dirname "$0")"

echo "========================================="
echo "LSP TRANSLATOR - Menú Principal"
echo "========================================="
echo ""
echo "1) Grabar nuevas señas"
echo "2) Entrenar modelo"
echo "3) Iniciar API"
echo "4) Hacer predicción"
echo "0) Salir"
echo ""
read -p "Selecciona una opción: " option

# Establecer PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

case $option in
    1)
        echo "🎥 Iniciando captura..."
        python src/capture/recorder.py
        ;;
    2)
        echo "🎓 Entrenando modelo..."
        python src/training/train.py
        ;;
    3)
        echo "🚀 Iniciando API en http://localhost:8000"
        python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
        ;;
    0)
        echo "Adiós!"
        exit 0
        ;;
    *)
        echo "Opción inválida"
        ;;
esac