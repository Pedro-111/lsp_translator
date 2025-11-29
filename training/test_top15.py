"""
test_top15.py - Probar el modelo Top 15
"""

import numpy as np
import pickle
import json
from pathlib import Path
import tensorflow as tf

def test_top15_model():
    """Prueba el modelo entrenado con Top 15 señas"""
    
    models_dir = Path("src/models")
    
    # Cargar modelo
    model_path = models_dir / "lsp_temporal_top15.h5"
    if not model_path.exists():
        print("❌ Modelo Top 15 no encontrado")
        return
    
    model = tf.keras.models.load_model(str(model_path))
    
    # Cargar metadata
    metadata_path = models_dir / "temporal_metadata_top15.json"
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    print("\n🎯 MODELO TOP 15 - INFORMACIÓN")
    print("="*50)
    print(f"• Clases: {len(metadata['classes'])}")
    print(f"• Secuencias de entrenamiento: {metadata['total_sequences']}")
    print(f"• Arquitectura: {metadata['model_type']}")
    
    print(f"\n📋 15 SEÑAS RECONOCIBLES:")
    for i, cls in enumerate(metadata['classes']):
        count = metadata['class_distribution'].get(cls, 0)
        print(f"  {i+1:2d}. {cls} ({count} muestras)")
    
    print(f"\n✅ Modelo Top 15 cargado correctamente")
    print(f"💡 Listo para usar en tiempo real")

if __name__ == "__main__":
    test_top15_model()