"""
main.py - API FastAPI LSP Translator v4.0
Soporte para: Letras, Números, Palabras (Top 15)
"""

import sys
import os
from pathlib import Path

# ========================================
# CONFIGURACIÓN DE RUTAS - CORREGIDA
# ========================================
# Obtener el directorio actual del archivo
current_file = Path(__file__).resolve()
# Subir niveles: src/api/main.py -> src/api -> src -> lsp_translator/
src_dir = current_file.parent.parent
project_root = src_dir.parent

# Agregar project_root al path de Python
sys.path.insert(0, str(project_root))

# Ahora puedes importar config
from config.settings import MEDIAPIPE_CONFIG, MODELS_DIR

# El resto de las importaciones...
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
import pickle
import json
from typing import List, Optional, Dict

# ========================================
# Inicialización FastAPI
# ========================================
app = FastAPI(
    title="LSP Translator API",
    version="4.0",
    description="API de traducción Lengua de Señas Peruana - Letras, Números y Top 15 Palabras"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================================
# MediaPipe
# ========================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(**MEDIAPIPE_CONFIG)

# ========================================
# Carga de Modelos
# ========================================
class ModelLoaderV4:
    """Carga modelos V4: Estático + Temporal Top 15"""
    
    def __init__(self):
        self.static_model = None
        self.temporal_model = None
        self.encoders = {}
        self.metadata = {}
        self.version = "V4"
    
    def load(self):
        """Carga todos los modelos disponibles"""
        
        models_dir = Path(MODELS_DIR)
        success = False
        
        # 1. Cargar encoders
        encoders_path = models_dir / "label_encoders_v4.pkl"
        if encoders_path.exists():
            with open(encoders_path, 'rb') as f:
                self.encoders = pickle.load(f)
            print(f"✅ Encoders cargados: {list(self.encoders.keys())}")
        
        # 2. Cargar metadata
        metadata_path = models_dir / "model_metadata_v4.json"
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            print(f"✅ Metadata cargada")
        
        # 3. Cargar modelo estático
        static_path = models_dir / "lsp_static_v4.h5"
        if static_path.exists():
            try:
                self.static_model = tf.keras.models.load_model(str(static_path))
                print(f"✅ Modelo Estático cargado")
                success = True
            except Exception as e:
                print(f"❌ Error cargando estático: {e}")
        
        # 4. Cargar modelo temporal (Top 15)
        temporal_path = models_dir / "lsp_temporal_top15.h5"
        if temporal_path.exists():
            try:
                self.temporal_model = tf.keras.models.load_model(str(temporal_path))
                print(f"✅ Modelo Temporal (Top 15) cargado")
                success = True
            except Exception as e:
                print(f"❌ Error cargando temporal: {e}")
        
        return success
    
    def predict_static(self, landmarks: np.ndarray, task: str = "letras", top_k: int = 3):
        """Predice letras o números"""
        
        if self.static_model is None:
            return []
        
        if task not in ['letras', 'numeros']:
            return []
        
        if task not in self.encoders:
            return []
        
        try:
            # Reshape a (1, 63)
            arr = landmarks.reshape(1, -1).astype(np.float32)
            
            # Predecir
            outputs = self.static_model.predict(arr, verbose=0)
            
            # Seleccionar salida correcta
            if task == "letras":
                preds = outputs[0][0]
            else:  # numeros
                preds = outputs[1][0]
            
            # Top K
            top_idx = np.argsort(preds)[::-1][:top_k]
            encoder = self.encoders[task]
            labels = encoder.inverse_transform(top_idx)
            confs = preds[top_idx]
            
            return [
                {"label": str(labels[i]), "confidence": float(confs[i])}
                for i in range(len(top_idx))
            ]
        
        except Exception as e:
            print(f"Error en predict_static: {e}")
            return []
    
    def predict_temporal(self, sequence: np.ndarray, max_length: int = 50, top_k: int = 3):
        """Predice palabras (Top 15)"""
        
        if self.temporal_model is None:
            return []
        
        if 'palabras' not in self.encoders:
            return []
        
        try:
            # Padding
            if len(sequence) < max_length:
                padded = np.zeros((max_length, 63), dtype=np.float32)
                padded[:len(sequence)] = sequence
                sequence = padded
            elif len(sequence) > max_length:
                sequence = sequence[:max_length]
            
            # Reshape a (1, max_length, 63)
            arr = sequence.reshape(1, max_length, 63).astype(np.float32)
            
            # Predecir
            preds = self.temporal_model.predict(arr, verbose=0)[0]
            
            # Top K
            top_idx = np.argsort(preds)[::-1][:top_k]
            encoder = self.encoders['palabras']
            labels = encoder.inverse_transform(top_idx)
            confs = preds[top_idx]
            
            return [
                {"label": str(labels[i]), "confidence": float(confs[i])}
                for i in range(len(top_idx))
            ]
        
        except Exception as e:
            print(f"Error en predict_temporal: {e}")
            return []


# Instancia global
loader = ModelLoaderV4()

# ========================================
# Modelos Pydantic
# ========================================
class PredictionRequest(BaseModel):
    landmarks: List[float]
    task: str = "letras"  # letras, numeros, palabras
    top_k: int = 3

class SequencePredictionRequest(BaseModel):
    sequence: List[List[float]]  # Lista de frames
    top_k: int = 3

# ========================================
# Rutas
# ========================================
@app.on_event("startup")
async def startup():
    """Carga modelos al iniciar"""
    if loader.load():
        print(f"\n✅ API LSP Translator v4.0 lista")
    else:
        print(f"\n⚠️  Algunos modelos no se cargaron")

@app.get("/")
def root():
    """Endpoint raíz"""
    return {
        "status": "API LSP Translator v4.0 funcionando",
        "version": loader.version,
        "models": {
            "static": loader.static_model is not None,
            "temporal": loader.temporal_model is not None
        },
        "tasks": list(loader.encoders.keys())
    }

@app.get("/status")
def status():
    """Estado de la API"""
    return {
        "version": loader.version,
        "models": {
            "static": loader.static_model is not None,
            "temporal": loader.temporal_model is not None
        },
        "tasks": list(loader.encoders.keys()),
        "num_classes": {
            task: len(loader.encoders[task].classes_)
            for task in loader.encoders.keys()
        },
        "metadata": loader.metadata
    }

@app.get("/tasks")
def get_tasks():
    """Lista tareas disponibles y sus clases"""
    return {
        "tasks": list(loader.encoders.keys()),
        "classes": {
            task: list(loader.encoders[task].classes_)
            for task in loader.encoders.keys()
        }
    }

@app.post("/predict")
def predict(req: PredictionRequest):
    """
    Predice desde landmarks (frame único)
    
    - task='letras': Predice letra del alfabeto
    - task='numeros': Predice número (0-13)
    - task='palabras': Predice palabra Top 15 (de un solo frame, menos preciso)
    """
    
    if len(req.landmarks) != 63:
        raise HTTPException(
            status_code=400,
            detail=f"Se esperan 63 landmarks, recibidos {len(req.landmarks)}"
        )
    
    try:
        landmarks = np.array(req.landmarks, dtype=np.float32)
        
        # Predecir según tarea
        if req.task in ['letras', 'numeros']:
            predictions = loader.predict_static(landmarks, task=req.task, top_k=req.top_k)
        
        elif req.task == 'palabras':
            # Para palabras, convertir frame único a secuencia repetida
            sequence = np.tile(landmarks, (10, 1))  # Repetir 10 frames
            predictions = loader.predict_temporal(sequence, top_k=req.top_k)
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Tarea '{req.task}' no válida. Opciones: letras, numeros, palabras"
            )
        
        if not predictions:
            raise HTTPException(
                status_code=500,
                detail="Error en la predicción"
            )
        
        return {
            "predictions": predictions,
            "task": req.task,
            "confidence": predictions[0]["confidence"]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_sequence")
def predict_sequence(req: SequencePredictionRequest):
    """
    Predice palabra desde secuencia de frames (RECOMENDADO para palabras)
    
    Envía una secuencia de landmarks capturados en el tiempo.
    Ejemplo: [[frame1_63_landmarks], [frame2_63_landmarks], ...]
    """
    
    try:
        # Validar secuencia
        if len(req.sequence) == 0:
            raise HTTPException(status_code=400, detail="Secuencia vacía")
        
        # Convertir a numpy
        sequence = np.array(req.sequence, dtype=np.float32)
        
        # Validar dimensiones
        if sequence.ndim != 2 or sequence.shape[1] != 63:
            raise HTTPException(
                status_code=400,
                detail=f"Cada frame debe tener 63 landmarks. Shape recibido: {sequence.shape}"
            )
        
        # Predecir
        predictions = loader.predict_temporal(sequence, top_k=req.top_k)
        
        if not predictions:
            raise HTTPException(
                status_code=500,
                detail="Error en la predicción de secuencia"
            )
        
        return {
            "predictions": predictions,
            "task": "palabras",
            "sequence_length": len(req.sequence),
            "confidence": predictions[0]["confidence"]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_image")
async def predict_image(
    file: UploadFile = File(...), 
    task: str = Query("letras", description="Tarea: letras, numeros"),
    top_k: int = Query(3, description="Top K predicciones")
):
    """
    Predice desde imagen (letras o números)
    
    Para palabras, usa /predict_sequence con múltiples frames
    """
    
    if task not in ['letras', 'numeros']:
        raise HTTPException(
            status_code=400,
            detail="Para imágenes solo se soportan 'letras' o 'numeros'"
        )
    
    try:
        # Leer imagen
        img_bytes = await file.read()
        npimg = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Imagen inválida")
        
        # Detectar manos
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        if not results.multi_hand_landmarks:
            return {
                "hands_detected": 0,
                "predictions": [],
                "message": "No se detectaron manos"
            }
        
        # Predecir para cada mano
        all_predictions = []
        
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = np.array([
                [lm.x, lm.y, lm.z]
                for lm in hand_landmarks.landmark
            ]).flatten()
            
            predictions = loader.predict_static(landmarks, task=task, top_k=top_k)
            all_predictions.append(predictions)
        
        return {
            "hands_detected": len(results.multi_hand_landmarks),
            "task": task,
            "predictions": all_predictions
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health():
    """Health check"""
    return {"status": "healthy"}

# ========================================
# Ejecutar
# ========================================
if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*70)
    print("🚀 INICIANDO API LSP TRANSLATOR v4.0")
    print("="*70)
    print(f"\n📍 URL: http://0.0.0.0:8000")
    print(f"📖 Docs: http://0.0.0.0:8000/docs")
    print(f"📊 Status: http://0.0.0.0:8000/status")
    print(f"📋 Tasks: http://0.0.0.0:8000/tasks")
    print("\n" + "="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)