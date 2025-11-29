"""
recorder.py - Captura de señas en tiempo real
Versión: 2.1 - Soporte para letras, números multinúmero y palabras
"""

import cv2
import mediapipe as mp
import csv
import os
import numpy as np
from pathlib import Path
from datetime import datetime
import sys

# Corrección del import
sys.path.append(str(Path(__file__).parents[2]))
from config.settings import LETRAS, NUMEROS, PALABRAS_COMUNES, DATA_DIR, MEDIAPIPE_CONFIG

class SignRecorder:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        self.hands = self.mp_hands.Hands(**MEDIAPIPE_CONFIG)
        
        # Crear directorios dentro de data/raw
        self.letras_dir = Path(DATA_DIR) / "letras"
        self.numeros_dir = Path(DATA_DIR) / "numeros"
        self.palabras_dir = Path(DATA_DIR) / "palabras"
        self.letras_dir.mkdir(parents=True, exist_ok=True)
        self.numeros_dir.mkdir(parents=True, exist_ok=True)
        self.palabras_dir.mkdir(parents=True, exist_ok=True)
        
        # Estado
        self.recording = False
        self.current_label = None
        self.modo = "letras"  # letras, numeros o palabras

        # Buffer para números de varios dígitos
        self.numero_buffer = ""

    def get_hand_landmarks(self, frame):
        """Extrae 21 puntos (x,y,z) de las manos"""
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        
        hands_data = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                coords = np.array([
                    [lm.x, lm.y, lm.z] 
                    for lm in hand_landmarks.landmark
                ]).flatten()
                hands_data.append(coords)
                
        return hands_data, results
    
    def save_recording(self, landmarks, label):
        """Guarda las coordenadas en CSV"""
        if self.modo == "letras":
            csv_dir = self.letras_dir
        elif self.modo == "numeros":
            csv_dir = self.numeros_dir
        else:
            csv_dir = self.palabras_dir
            
        csv_path = csv_dir / f"{label}.csv"
        
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            for coord in landmarks:
                writer.writerow(coord)
    
    def draw_ui(self, frame, results):
        """Dibuja información en pantalla"""
        h, w, _ = frame.shape
        
        # Dibujar manos
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
        
        # Texto informativo
        status_text = f"GRABANDO: {self.current_label}" if self.recording else "Esperando..."
        color = (0, 0, 255) if self.recording else (0, 255, 0)
        
        cv2.putText(frame, status_text, (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Modo: {self.modo.upper()}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        # Mostrar número en construcción
        if self.modo == "numeros":
            cv2.putText(frame, f"Número: {self.numero_buffer}", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 255, 180), 2)
        
        cv2.putText(frame, "L=Letras, N=Números, P=Palabras, ESC=Salir", (10, h-20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return frame
    
    def run(self):
        """Loop principal"""
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            hands_data, results = self.get_hand_landmarks(frame)
            frame = self.draw_ui(frame, results)
            
            # Guardar si está grabando
            if self.recording and hands_data:
                self.save_recording(hands_data, self.current_label)
            
            cv2.imshow("LSP Recorder", frame)
            
            # Controles
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break

            elif key == ord('l'):  # Letras
                self.modo = "letras"
                self.recording = False
                print("Modo cambiado a: LETRAS")

            elif key == ord('n'):  # Números
                self.modo = "numeros"
                self.recording = False
                self.numero_buffer = ""
                print("Modo cambiado a: NÚMEROS")

            elif key == ord('p'):  # Palabras
                self.modo = "palabras"
                self.recording = False
                print("Modo cambiado a: PALABRAS")
            

            # =====================================================
            #            MODO LETRAS (sin cambios)
            # =====================================================
            if self.modo == "letras" and key in range(ord('a'), ord('z') + 1):
                letra = chr(key).upper()
                if letra in LETRAS:
                    self.current_label = letra
                    self.recording = not self.recording
                    print(f"{'Iniciando' if self.recording else 'Deteniendo'} grabación para: {letra}")

            # =====================================================
            #            MODO NÚMEROS con soporte multi-dígito
            # =====================================================
            elif self.modo == "numeros":

                # Si presiona un dígito
                if key in range(ord('0'), ord('9') + 1):
                    self.numero_buffer += chr(key)
                    print("Número actual:", self.numero_buffer)

                # Backspace (borrar último)
                elif key == 8:
                    self.numero_buffer = self.numero_buffer[:-1]
                    print("Número actual:", self.numero_buffer)

                # ENTER → iniciar/detener grabación
                elif key == 13 and self.numero_buffer != "":
                    self.current_label = self.numero_buffer
                    self.recording = not self.recording
                    print(f"{'Iniciando' if self.recording else 'Deteniendo'} grabación para número: {self.current_label}")

                    if not self.recording:
                        self.numero_buffer = ""  # limpiar cuando termina
            

            # =====================================================
            #            MODO PALABRAS (igual que antes)
            # =====================================================
            elif self.modo == "palabras" and key != 255:
                char = chr(key)
                if char.isalnum() or char in ['_', ' ']:
                    self.current_label = char
                    self.recording = not self.recording
                    print(f"{'Iniciando' if self.recording else 'Deteniendo'} grabación para carácter: {char}")
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    recorder = SignRecorder()
    recorder.run()
