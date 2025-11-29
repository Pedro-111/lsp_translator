"""
test_model.py - Prueba universal para V1, V2, V3 y V4
Soporta automáticamente: modelos V1 (simple), V2 (multitarea), V3 (augmented) y V4 (híbrido)
"""

import sys
import os

current_file = os.path.abspath(__file__)
testing_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(testing_dir)
project_root = os.path.dirname(src_dir)

sys.path.insert(0, project_root)

import numpy as np
import tensorflow as tf
import pickle
from pathlib import Path
from typing import Dict, Tuple, List

from config.settings import MODELS_DIR, DATA_DIR

class UniversalModelLoader:
    """Carga automáticamente V1, V2, V3 o V4"""
    
    def __init__(self):
        self.model = None
        self.static_model = None
        self.temporal_model = None
        self.encoders = None
        self.version = None
        self.tasks = []
        self.is_hybrid = False  # V4 usa arquitectura híbrida
    
    def load(self):
        """Intenta cargar V4, V3, V2 o V1 en ese orden"""
        
        print("📂 Buscando modelos...")
        print()
        
        # Intentar V4 (híbrido)
        if self._try_load_v4():
            return True
        
        # Rutas V3
        MODEL_PATH_V3 = Path(MODELS_DIR) / "lsp_model_v3.h5"
        ENCODERS_PATH_V3 = Path(MODELS_DIR) / "label_encoders_v3.pkl"
        
        # Rutas V2
        MODEL_PATH_V2 = Path(MODELS_DIR) / "lsp_model_v2.h5"
        ENCODERS_PATH_V2 = Path(MODELS_DIR) / "label_encoders.pkl"
        
        # Rutas V1
        MODEL_PATH_V1 = Path(MODELS_DIR) / "lsp_model.h5"
        ENCODER_PATH_V1 = Path(MODELS_DIR) / "label_encoder.pkl"
        
        # Intentar V3
        if MODEL_PATH_V3.exists() and ENCODERS_PATH_V3.exists():
            try:
                self.model = tf.keras.models.load_model(str(MODEL_PATH_V3))
                with open(ENCODERS_PATH_V3, "rb") as f:
                    self.encoders = pickle.load(f)
                
                self.version = "V3"
                self.tasks = list(self.encoders.keys())
                
                print("✅ Modelo V3 cargado (Datos Aumentados)")
                print(f"   Tareas: {', '.join(self.tasks)}")
                
                return True
                
            except Exception as e:
                print(f"⚠️  Error cargando V3: {e}")
        
        # Intentar V2
        if MODEL_PATH_V2.exists() and ENCODERS_PATH_V2.exists():
            try:
                self.model = tf.keras.models.load_model(str(MODEL_PATH_V2))
                with open(ENCODERS_PATH_V2, "rb") as f:
                    self.encoders = pickle.load(f)
                
                self.version = "V2"
                self.tasks = list(self.encoders.keys())
                
                print("✅ Modelo V2 cargado (Multitarea)")
                print(f"   Tareas: {', '.join(self.tasks)}")
                
                return True
                
            except Exception as e:
                print(f"⚠️  Error cargando V2: {e}")
        
        # Intentar V1
        if MODEL_PATH_V1.exists() and ENCODER_PATH_V1.exists():
            try:
                self.model = tf.keras.models.load_model(str(MODEL_PATH_V1))
                with open(ENCODER_PATH_V1, "rb") as f:
                    encoder = pickle.load(f)
                
                self.encoders = {"letras": encoder}
                self.version = "V1"
                self.tasks = ["letras"]
                
                print("✅ Modelo V1 cargado (Solo Letras)")
                print(f"   Clases: {len(encoder.classes_)}")
                
                return True
                
            except Exception as e:
                print(f"⚠️  Error cargando V1: {e}")
        
        print("❌ No se encontraron modelos V1, V2, V3 ni V4")
        print(f"   Ubicación esperada: {MODELS_DIR}")
        return False
    
    def _try_load_v4(self):
        """Intenta cargar V4 (arquitectura híbrida)"""
        
        static_path = Path(MODELS_DIR) / "lsp_static_v4.h5"
        temporal_path = Path(MODELS_DIR) / "lsp_temporal_v4.h5"
        encoders_path = Path(MODELS_DIR) / "label_encoders_v4.pkl"
        
        if not encoders_path.exists():
            return False
        
        try:
            with open(encoders_path, "rb") as f:
                self.encoders = pickle.load(f)
            
            # Cargar modelo estático
            if static_path.exists():
                self.static_model = tf.keras.models.load_model(str(static_path))
            
            # Cargar modelo temporal
            if temporal_path.exists():
                self.temporal_model = tf.keras.models.load_model(str(temporal_path))
            
            if self.static_model is None and self.temporal_model is None:
                return False
            
            self.version = "V4"
            self.is_hybrid = True
            self.tasks = list(self.encoders.keys())
            
            print("✅ Modelo V4 cargado (Híbrido)")
            print(f"   Estático: {'✓' if self.static_model else '✗'}")
            print(f"   Temporal: {'✓' if self.temporal_model else '✗'}")
            print(f"   Tareas: {', '.join(self.tasks)}")
            
            return True
            
        except Exception as e:
            print(f"⚠️  Error cargando V4: {e}")
            return False
    
    def predict(self, frame_data: np.ndarray, task: str = "letras", 
                top_k: int = 3) -> List[Tuple[str, float]]:
        """Predice desde un frame"""
        
        if task not in self.encoders:
            print(f"❌ Tarea '{task}' no disponible")
            return []
        
        # V4 con arquitectura híbrida
        if self.is_hybrid:
            if task in ['letras', 'numeros']:
                if self.static_model is None:
                    return []
                
                arr = frame_data.reshape(1, -1).astype(np.float32)
                outputs = self.static_model.predict(arr, verbose=0)
                
                if task == "letras":
                    preds = outputs[0][0]
                else:  # numeros
                    preds = outputs[1][0]
            
            elif task == 'palabras':
                if self.temporal_model is None:
                    return []
                
                # Para palabras necesitamos secuencia, usar frame repetido
                arr = frame_data.reshape(1, -1).astype(np.float32)
                max_len = self.temporal_model.input_shape[1]
                sequence = np.tile(arr, (max_len, 1)).reshape(1, max_len, -1)
                
                preds = self.temporal_model.predict(sequence, verbose=0)[0]
            
            else:
                return []
        
        # V1, V2, V3 con arquitectura unificada
        else:
            arr = frame_data.reshape(1, -1).astype(np.float32)
            
            if self.version in ["V2", "V3"]:
                outputs = self.model.predict(arr, verbose=0)
                
                if isinstance(outputs, dict):
                    preds = outputs[f"output_{task}"][0]
                elif isinstance(outputs, list):
                    task_idx = self.tasks.index(task)
                    preds = outputs[task_idx][0]
                else:
                    preds = outputs[0]
            else:  # V1
                preds = self.model.predict(arr, verbose=0)[0]
        
        # Top K
        top_k_idx = np.argsort(preds)[::-1][:top_k]
        encoder = self.encoders[task]
        labels = encoder.inverse_transform(top_k_idx)
        confs = preds[top_k_idx]
        
        return list(zip(labels, confs))


def main():
    """Main"""
    
    # Cargar modelo
    loader = UniversalModelLoader()
    
    if not loader.load():
        print("\n❌ Por favor entrena un modelo primero:")
        print("   python src/training/train_v4.py  (recomendado)")
        print("   python src/training/train.py")
        return
    
    print()
    print("=" * 70)
    print("🧪 PRUEBAS DE PREDICCIÓN")
    print("=" * 70)
    print()
    
    # Probar cada tarea disponible
    for task in loader.tasks:
        # Saltar palabras en V4 si no hay datos CSV
        if loader.is_hybrid and task == 'palabras':
            print(f"{'='*70}")
            print(f"📋 TAREA: {task.upper()}")
            print(f"{'='*70}")
            print("⚠️  Palabras requiere dataset PUCP con secuencias")
            print("   Ver test_model_v4.py para pruebas temporales")
            print()
            continue
        
        print(f"{'='*70}")
        print(f"📋 TAREA: {task.upper()}")
        print(f"{'='*70}")
        
        encoder = loader.encoders[task]
        print(f"Clases ({len(encoder.classes_)}): {list(encoder.classes_)[:10]}{'...' if len(encoder.classes_) > 10 else ''}")
        print()
        
        # Buscar archivos CSV - priorizar augmented si existe
        task_dir_aug = Path(DATA_DIR) / f"{task}_augmented"
        task_dir = Path(DATA_DIR) / task
        
        if task_dir_aug.exists() and list(task_dir_aug.glob("*.csv")):
            selected_dir = task_dir_aug
            print(f"📁 Usando datos AUMENTADOS: {task}_augmented")
        elif task_dir.exists():
            selected_dir = task_dir
            print(f"📁 Usando datos ORIGINALES: {task}")
        else:
            print(f"⚠️  No existe directorio: {task_dir}\n")
            continue
        
        csv_files = sorted(list(selected_dir.glob("*.csv")))
        
        if not csv_files:
            print(f"⚠️  No hay archivos CSV\n")
            continue
        
        print(f"   Archivos encontrados: {len(csv_files)}")
        print()
        
        # Probar primeros 5
        correctos = 0
        total = 0
        
        for csv_file in csv_files[:5]:
            label = csv_file.stem.replace("_augmented", "")
            
            try:
                # Cargar datos
                data = np.loadtxt(csv_file, delimiter=",")
                
                if data.ndim == 1:
                    data = np.expand_dims(data, axis=0)
                
                # Promediar frames
                frame_promedio = data.mean(axis=0)
                
                # Predecir
                predictions = loader.predict(frame_promedio, task=task, top_k=3)
                
                if predictions:
                    print(f"📄 {label}.csv ({len(data)} frames)")
                    for i, (pred_label, conf) in enumerate(predictions):
                        if i == 0:
                            es_correcto = pred_label == label
                            marca = "✅ CORRECTO" if es_correcto else "❌ INCORRECTO"
                            if es_correcto:
                                correctos += 1
                            total += 1
                        else:
                            marca = ""
                        print(f"   {i+1}. {pred_label:15} {conf*100:6.2f}% {marca}")
                    print()
                    
            except Exception as e:
                print(f"❌ Error en {csv_file}: {e}\n")
        
        if total > 0:
            accuracy = (correctos / total) * 100
            print(f"📊 Precisión en muestra: {correctos}/{total} = {accuracy:.1f}%")
        
        print()
    
    print("=" * 70)
    print("✅ Pruebas completadas")
    print("=" * 70)


if __name__ == "__main__":
    main()