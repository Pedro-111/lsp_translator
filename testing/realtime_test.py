"""
realtime_test.py - Prueba en tiempo real con cámara (V1 + V2 + V3 + V4)
Actualizado para modelos V4: lsp_static_v4.h5 + lsp_temporal_top15.h5
"""

import sys
import os

current_file = os.path.abspath(__file__)
testing_dir = os.path.dirname(current_file)
src_dir = os.path.dirname(testing_dir)
project_root = os.path.dirname(src_dir)

sys.path.insert(0, project_root)

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
from pathlib import Path
from typing import List, Tuple
import time
from collections import deque

from config.settings import MEDIAPIPE_CONFIG, MODELS_DIR, DATA_DIR

class UniversalModelLoader:
    """Carga automáticamente V1, V2, V3 o V4"""
    
    def __init__(self):
        self.model = None
        self.static_model = None
        self.temporal_model = None
        self.encoders = None
        self.version = None
        self.tasks = []
        self.is_hybrid = False
    
    def load(self):
        """Intenta cargar V4, V3, V2 o V1"""
        
        # Intentar V4 primero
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
                return True
            except:
                pass
        
        # Intentar V2
        if MODEL_PATH_V2.exists() and ENCODERS_PATH_V2.exists():
            try:
                self.model = tf.keras.models.load_model(str(MODEL_PATH_V2))
                with open(ENCODERS_PATH_V2, "rb") as f:
                    self.encoders = pickle.load(f)
                
                self.version = "V2"
                self.tasks = list(self.encoders.keys())
                return True
            except:
                pass
        
        # Intentar V1
        if MODEL_PATH_V1.exists() and ENCODER_PATH_V1.exists():
            try:
                self.model = tf.keras.models.load_model(str(MODEL_PATH_V1))
                with open(ENCODER_PATH_V1, "rb") as f:
                    encoder = pickle.load(f)
                
                self.encoders = {"letras": encoder}
                self.version = "V1"
                self.tasks = ["letras"]
                return True
            except:
                pass
        
        return False
    
    def _try_load_v4(self):
        """Intenta cargar V4 - ACTUALIZADO para modelos generados"""
        
        static_path = Path(MODELS_DIR) / "lsp_static_v4.h5"
        temporal_path = Path(MODELS_DIR) / "lsp_temporal_top15.h5"  # NOMBRE CORREGIDO
        encoders_path = Path(MODELS_DIR) / "label_encoders_v4.pkl"
        metadata_path = Path(MODELS_DIR) / "model_metadata_v4.json"
        
        print(f"🔍 Buscando modelos V4...")
        print(f"   Estático: {static_path.exists()}")
        print(f"   Temporal: {temporal_path.exists()}")
        print(f"   Encoders: {encoders_path.exists()}")
        print(f"   Metadata: {metadata_path.exists()}")
        
        if not encoders_path.exists():
            print("❌ No se encontraron encoders V4")
            return False
        
        try:
            with open(encoders_path, "rb") as f:
                self.encoders = pickle.load(f)
            print(f"✅ Encoders V4 cargados: {list(self.encoders.keys())}")
            
            # Cargar modelos disponibles
            models_loaded = False
            
            if static_path.exists():
                try:
                    self.static_model = tf.keras.models.load_model(str(static_path))
                    print("✅ Modelo estático V4 cargado")
                    models_loaded = True
                except Exception as e:
                    print(f"❌ Error cargando modelo estático: {e}")
            
            if temporal_path.exists():
                try:
                    self.temporal_model = tf.keras.models.load_model(str(temporal_path))
                    print("✅ Modelo temporal V4 (Top 15) cargado")
                    models_loaded = True
                except Exception as e:
                    print(f"❌ Error cargando modelo temporal: {e}")
            
            if not models_loaded:
                print("❌ No se pudo cargar ningún modelo V4")
                return False
            
            self.version = "V4"
            self.is_hybrid = True
            self.tasks = list(self.encoders.keys())
            
            # Mostrar información de clases
            for task in self.tasks:
                num_classes = len(self.encoders[task].classes_)
                print(f"   📊 {task}: {num_classes} clases")
            
            return True
            
        except Exception as e:
            print(f"❌ Error cargando V4: {e}")
            return False
    
    def predict(self, frame_data: np.ndarray, task: str = "letras", 
                top_k: int = 3) -> List[Tuple[str, float]]:
        """Predice desde un frame - ACTUALIZADO para V4"""
        
        if task not in self.encoders:
            return []
        
        # V4 híbrido
        if self.is_hybrid:
            if task in ['letras', 'numeros']:
                if self.static_model is None:
                    return []
                
                try:
                    arr = frame_data.reshape(1, -1).astype(np.float32)
                    outputs = self.static_model.predict(arr, verbose=0)
                    
                    if task == "letras":
                        preds = outputs[0][0]
                    else:  # numeros
                        preds = outputs[1][0]
                    
                    # Top K
                    top_k_idx = np.argsort(preds)[::-1][:top_k]
                    encoder = self.encoders[task]
                    labels = encoder.inverse_transform(top_k_idx)
                    confs = preds[top_k_idx]
                    
                    return list(zip(labels, confs))
                    
                except Exception as e:
                    print(f"❌ Error en predicción estática: {e}")
                    return []
            
            elif task == 'palabras':
                if self.temporal_model is None:
                    return []
                
                try:
                    # Para palabras en modo estático, usar frame único
                    arr = frame_data.reshape(1, -1).astype(np.float32)
                    max_len = self.temporal_model.input_shape[1]
                    sequence = np.tile(arr, (max_len, 1)).reshape(1, max_len, -1)
                    
                    preds = self.temporal_model.predict(sequence, verbose=0)[0]
                    
                    # Top K
                    top_k_idx = np.argsort(preds)[::-1][:top_k]
                    encoder = self.encoders['palabras']
                    labels = encoder.inverse_transform(top_k_idx)
                    confs = preds[top_k_idx]
                    
                    return list(zip(labels, confs))
                    
                except Exception as e:
                    print(f"❌ Error en predicción temporal: {e}")
                    return []
            
            else:
                return []
        
        # V1, V2, V3 (código original)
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


class PhraseDetectorV4:
    """Detector de frases para V4 temporal - ACTUALIZADO"""
    
    def __init__(self, loader, pause_threshold=1.0, min_frames=8):
        self.loader = loader
        self.pause_threshold = pause_threshold
        self.min_frames = min_frames
        
        self.buffer = deque(maxlen=50)  # Buffer más grande para secuencias
        self.last_movement_time = time.time()
        self.last_frame = None
        
        self.phrase_detected = None
        self.phrase_confidence = 0.0
        
        # Estadísticas
        self.prediction_count = 0
    
    def add_frame(self, landmarks):
        """Añade frame y detecta frases - MEJORADO"""
        
        has_movement = self._has_movement(landmarks)
        
        if has_movement:
            self.buffer.append(landmarks)
            self.last_movement_time = time.time()
            self.last_frame = landmarks.copy()
            self.phrase_detected = None
        
        pause_duration = time.time() - self.last_movement_time
        
        # Detectar frase cuando hay pausa después de movimiento
        if (pause_duration > self.pause_threshold and 
            len(self.buffer) >= self.min_frames and
            self.loader.temporal_model):
            
            try:
                sequence = np.array(list(self.buffer))
                max_len = self.loader.temporal_model.input_shape[1]
                
                # Aplicar padding o truncamiento
                if sequence.shape[0] < max_len:
                    padded = np.zeros((max_len, sequence.shape[1]))
                    padded[:sequence.shape[0]] = sequence
                    sequence = padded
                elif sequence.shape[0] > max_len:
                    sequence = sequence[:max_len]
                
                # Predecir
                sequence_input = sequence.reshape(1, max_len, -1).astype(np.float32)
                preds = self.loader.temporal_model.predict(sequence_input, verbose=0)[0]
                
                # Obtener mejor predicción
                top_idx = np.argmax(preds)
                encoder = self.loader.encoders['palabras']
                self.phrase_detected = encoder.inverse_transform([top_idx])[0]
                self.phrase_confidence = preds[top_idx]
                
                self.prediction_count += 1
                print(f"🎯 Frase detectada #{self.prediction_count}: {self.phrase_detected} ({self.phrase_confidence*100:.1f}%)")
                
                # Limpiar buffer después de detección exitosa
                self.buffer.clear()
                
            except Exception as e:
                print(f"❌ Error en detección de frase: {e}")
                self.phrase_detected = None
        
        return self.phrase_detected, self.phrase_confidence
    
    def _has_movement(self, current_landmarks):
        """Detecta movimiento - MEJORADO"""
        if self.last_frame is None:
            return True
        
        # Calcular distancia euclidiana entre landmarks
        movement = np.linalg.norm(current_landmarks - self.last_frame)
        threshold = 0.02  # Ajustado para mejor sensibilidad
        
        return movement > threshold
    
    def get_buffer_status(self):
        """Estado del buffer - MEJORADO"""
        current_time = time.time()
        pause_time = current_time - self.last_movement_time
        
        return {
            'frames': len(self.buffer),
            'max_frames': self.buffer.maxlen,
            'pause_time': pause_time,
            'needed_frames': self.min_frames,
            'ready_for_detection': (pause_time > self.pause_threshold and 
                                  len(self.buffer) >= self.min_frames)
        }


class RealtimeSignDetector:
    """Detector en tiempo real universal - ACTUALIZADO"""
    
    def __init__(self, model_loader: UniversalModelLoader):
        self.loader = model_loader
        
        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(**MEDIAPIPE_CONFIG)
        
        # Detector de frases (solo para V4)
        self.phrase_detector = None
        if self.loader.is_hybrid and self.loader.temporal_model:
            self.phrase_detector = PhraseDetectorV4(self.loader)
            print("✅ Detector de frases temporal ACTIVADO")
        
        # Estado
        self.current_task = "letras"
        self.mode = "static"  # "static" o "temporal"
        self.fps = 0
        self.frame_count = 0
        self.last_time = time.time()
        
        # Estabilización
        self.prediction_history = deque(maxlen=5)
        
        # Estadísticas
        self.hand_detected = False
    
    def get_hand_landmarks(self, frame):
        """Extrae landmarks - MEJORADO"""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        hands_data = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Normalizar landmarks
                coords = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in hand_landmarks.landmark
                ]).flatten()
                hands_data.append(coords)
            
            self.hand_detected = True
        else:
            self.hand_detected = False
        
        return hands_data, results
    
    def get_stable_prediction(self, predictions):
        """Estabiliza predicciones - MEJORADO"""
        if not predictions:
            return predictions
        
        # Solo estabilizar si tenemos suficiente historial
        if len(self.prediction_history) >= 3:
            from collections import Counter
            most_common = Counter(self.prediction_history).most_common(1)[0][0]
            
            # Reordenar para poner la más común primero
            for i, (label, conf) in enumerate(predictions):
                if label == most_common:
                    return [(most_common, predictions[0][1])] + [p for p in predictions if p[0] != most_common]
        
        return predictions
    
    def draw_info(self, frame, hands_data, results):
        """Dibuja UI - MEJORADO"""
        h, w, _ = frame.shape
        
        # Dibujar manos
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(255,255,255), thickness=2)
                )
        
        # FPS
        self.frame_count += 1
        now = time.time()
        if now - self.last_time > 1:
            self.fps = self.frame_count / (now - self.last_time)
            self.frame_count = 0
            self.last_time = now
        
        # Panel superior izquierdo - Información del sistema
        panel_height = 200 if self.mode == "temporal" else 150
        cv2.rectangle(frame, (0, 0), (450, panel_height), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (450, panel_height), (0, 255, 0), 2)
        
        # Información del sistema
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Versión del modelo
        version_color = (255, 215, 0)  # Dorado para V4
        cv2.putText(frame, f"Modelo: {self.loader.version} HYBRID", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, version_color, 2)
        
        # Modo actual
        if self.mode == "temporal":
            mode_text = f"Modo: FRASES TEMPORALES"
            mode_color = (255, 165, 0)  # Naranja
        else:
            mode_text = f"Modo: {self.current_task.upper()} (ESTÁTICO)"
            mode_color = (255, 200, 0)  # Amarillo
        
        cv2.putText(frame, mode_text, (10, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_color, 2)
        
        # Información de clases
        if self.mode == "static":
            num_classes = len(self.loader.encoders[self.current_task].classes_)
            task_type = "Letras" if self.current_task == "letras" else "Números"
            cv2.putText(frame, f"{task_type}: {num_classes} clases", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        else:
            num_words = len(self.loader.encoders['palabras'].classes_)
            cv2.putText(frame, f"Palabras Top {num_words}", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Estado del buffer (modo temporal)
        if self.mode == "temporal" and self.phrase_detector:
            status = self.phrase_detector.get_buffer_status()
            
            buffer_color = (0, 255, 0) if status['ready_for_detection'] else (200, 200, 200)
            buffer_text = f"Buffer: {status['frames']}/{status['max_frames']}"
            pause_text = f"Pausa: {status['pause_time']:.1f}s/{self.phrase_detector.pause_threshold}s"
            ready_text = "LISTO" if status['ready_for_detection'] else "ACUMULANDO..."
            
            cv2.putText(frame, buffer_text, (10, 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, buffer_color, 1)
            cv2.putText(frame, pause_text, (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, buffer_color, 1)
            cv2.putText(frame, ready_text, (10, 170),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, buffer_color, 1)
        
        # Controles en la parte inferior
        cv2.rectangle(frame, (0, h-90), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h-90), (w, h), (0, 255, 255), 2)
        
        control_parts = ["Controles:"]
        if "letras" in self.loader.tasks:
            control_parts.append("[L]Letras")
        if "numeros" in self.loader.tasks:
            control_parts.append("[N]Números")
        if "palabras" in self.loader.tasks and self.loader.is_hybrid:
            control_parts.append("[F]Frases")
        control_parts.append("[Q]Salir")
        
        control_text = "  ".join(control_parts)
        cv2.putText(frame, control_text, (10, h-60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Instrucciones específicas
        if self.mode == "temporal":
            instruction = "Realiza una seña continua y mantén la mano quieta para detectar"
        else:
            instruction = "Muestra una seña estática para reconocimiento"
        
        cv2.putText(frame, instruction, (10, h-30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Predicciones
        if hands_data:
            landmarks = hands_data[0]
            
            # Modo temporal (V4)
            if self.mode == "temporal" and self.phrase_detector:
                phrase, conf = self.phrase_detector.add_frame(landmarks)
                
                # Panel de frases detectadas
                panel_x = w - 400
                cv2.rectangle(frame, (panel_x, 0), (w, 150), (0, 0, 0), -1)
                cv2.rectangle(frame, (panel_x, 0), (w, 150), (255, 165, 0), 2)
                
                cv2.putText(frame, "DETECTOR DE FRASES:", (panel_x + 10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                
                if phrase:
                    cv2.putText(frame, f"'{phrase}'", (panel_x + 50, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    cv2.putText(frame, f"Confianza: {conf*100:.1f}%", (panel_x + 50, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                else:
                    cv2.putText(frame, "Realizando seña...", (panel_x + 50, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                    cv2.putText(frame, "Mantén mano quieta para detectar", (panel_x + 20, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Modo estático
            else:
                predictions = self.loader.predict(landmarks, task=self.current_task, top_k=3)
                predictions = self.get_stable_prediction(predictions)
                
                # Panel de predicciones estáticas
                panel_x = w - 350
                cv2.rectangle(frame, (panel_x, 0), (w, 180), (0, 0, 0), -1)
                cv2.rectangle(frame, (panel_x, 0), (w, 180), (0, 255, 255), 2)
                
                task_display = "LETRAS" if self.current_task == "letras" else "NÚMEROS"
                cv2.putText(frame, f"PREDICCIONES {task_display}:", (panel_x + 10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                for i, (label, conf) in enumerate(predictions):
                    y_pos = 60 + (i * 40)
                    
                    bar_width = int(300 * conf)
                    bar_color = (0, 255, 0) if i == 0 else (100, 100, 100)
                    text_color = (0, 255, 0) if i == 0 else (200, 200, 200)
                    
                    # Barra de confianza
                    cv2.rectangle(frame, (panel_x + 10, y_pos + 10),
                                (panel_x + 10 + bar_width, y_pos + 20), bar_color, -1)
                    cv2.rectangle(frame, (panel_x + 10, y_pos + 10),
                                (panel_x + 310, y_pos + 20), (100, 100, 100), 1)
                    
                    # Texto de predicción
                    cv2.putText(frame, f"{i+1}. {label}", (panel_x + 10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
                    cv2.putText(frame, f"{conf*100:.1f}%", (panel_x + 250, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
        
        else:
            # Sin mano detectada
            self.prediction_history.clear()
            if self.phrase_detector:
                self.phrase_detector.buffer.clear()
            
            panel_x = w - 300
            cv2.rectangle(frame, (panel_x, 0), (w, 100), (0, 0, 0), -1)
            cv2.rectangle(frame, (panel_x, 0), (w, 100), (0, 0, 255), 2)
            
            cv2.putText(frame, "MANO NO DETECTADA", (panel_x + 20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "Muestra tu mano a la cámara", (panel_x + 30, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame

    def run(self):
        """Loop principal - MEJORADO"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print(f"\n🎥 Cámara iniciada (1280x720)")
        print(f"📊 Modelo: {self.loader.version} HÍBRIDO")
        print(f"📋 Tareas disponibles: {', '.join(self.loader.tasks)}")
        
        # Mostrar información detallada de clases
        for task in self.loader.tasks:
            num_classes = len(self.loader.encoders[task].classes_)
            task_name = "Letras" if task == "letras" else "Números" if task == "numeros" else "Palabras"
            print(f"   {task_name}: {num_classes} clases")
        
        print(f"\n🎮 Controles:")
        print(f"   L = Cambiar a LETRAS (estático)")
        print(f"   N = Cambiar a NÚMEROS (estático)")
        if "palabras" in self.loader.tasks and self.loader.is_hybrid:
            print(f"   F = Cambiar a FRASES (temporal - Top 15)")
        print(f"   Q = Salir")
        print(f"\n💡 Instrucciones:")
        print(f"   - Modo Estático: Muestra una seña y mantén la pose")
        print(f"   - Modo Temporal: Realiza la seña completa y pausa al final")
        print(f"   - Para frases: La detección es automática al mantener la mano quieta")
        print(f"\n⏳ Iniciando reconocimiento...\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: No se pudo leer el frame de la cámara")
                break
            
            frame = cv2.flip(frame, 1)
            hands_data, results = self.get_hand_landmarks(frame)
            frame = self.draw_info(frame, hands_data, results)
            
            cv2.imshow("LSP Translator V4 - Reconocimiento en Tiempo Real", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n🛑 Cerrando aplicación...")
                break
            elif key == ord('l'):
                if "letras" in self.loader.tasks:
                    self.current_task = "letras"
                    self.mode = "static"
                    self.prediction_history.clear()
                    print("✅ Cambié a LETRAS (modo estático)")
            elif key == ord('n'):
                if "numeros" in self.loader.tasks:
                    self.current_task = "numeros"
                    self.mode = "static"
                    self.prediction_history.clear()
                    print("✅ Cambié a NÚMEROS (modo estático)")
            elif key == ord('f'):
                if self.loader.is_hybrid and "palabras" in self.loader.tasks:
                    self.mode = "temporal"
                    self.prediction_history.clear()
                    if self.phrase_detector:
                        self.phrase_detector.buffer.clear()
                    print("✅ Cambié a FRASES (modo temporal - Top 15)")
                    print("   💡 Realiza una seña y mantén la mano quieta para detectar")
        
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Cámara liberada")
        print("👋 ¡Hasta pronto!")


def main():
    """Main - MEJORADO"""
    print("=" * 70)
    print("🤖 LSP TRANSLATOR V4 - RECONOCIMIENTO EN TIEMPO REAL")
    print("=" * 70)
    
    print("📂 Cargando modelos...")
    loader = UniversalModelLoader()

    if not loader.load():
        print("❌ No se pudieron cargar los modelos")
        print("   Asegúrate de que los archivos estén en la carpeta models/")
        print("   Archivos necesarios V4:")
        print("   - lsp_static_v4.h5")
        print("   - lsp_temporal_top15.h5") 
        print("   - label_encoders_v4.pkl")
        print("   - model_metadata_v4.json")
        return

    print(f"\n🎉 Modelo {loader.version} cargado exitosamente!")
    
    # Iniciar detector
    detector = RealtimeSignDetector(loader)
    detector.run()


if __name__ == "__main__":
    main()