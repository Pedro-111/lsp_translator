"""
sign_animator.py - Visualiza las señas como animaciones
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import cv2
import numpy as np
import csv
from pathlib import Path
from config.settings import DATA_DIR

def visualizar_seña(csv_path, speed=50):
    """
    Visualiza una seña desde CSV
    speed: ms entre frames (menor = más rápido)
    """
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        frames = [np.array(row, dtype=np.float32) for row in reader]
    
    if not frames:
        print(f"❌ Archivo vacío: {csv_path}")
        return
    
    print(f"🎬 Reproduciendo: {Path(csv_path).stem}")
    print(f"   Frames: {len(frames)}")
    print(f"   Velocidad: {speed}ms por frame")
    print(f"   Presiona 'q' para pasar a siguiente, ESC para salir")
    print()
    
    w, h = 800, 600
    frame_idx = 0
    paused = False
    
    while frame_idx < len(frames):
        # Crear imagen negra
        img = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Convertir 63 valores a 21 puntos (x,y,z)
        frame_data = frames[frame_idx]
        pts = frame_data.reshape(21, 3)
        
        # Dibujar puntos
        for i, (x, y, z) in enumerate(pts):
            px = int(x * w)
            py = int(y * h)
            
            # Punta del dedo más roja, base más azul
            color = (int(z * 255), 0, int((1-z) * 255))
            cv2.circle(img, (px, py), 8, color, -1)
            cv2.circle(img, (px, py), 3, (255, 255, 255), -1)
        
        # Conectar puntos (19 conexiones MediaPipe)
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),      # Pulgar
            (0, 5), (5, 6), (6, 7), (7, 8),      # Índice
            (0, 9), (9, 10), (10, 11), (11, 12), # Medio
            (0, 13), (13, 14), (14, 15), (15, 16), # Anular
            (0, 17), (17, 18), (18, 19), (19, 20)  # Meñique
        ]
        
        for start, end in connections:
            x1, y1 = int(pts[start][0] * w), int(pts[start][1] * h)
            x2, y2 = int(pts[end][0] * w), int(pts[end][1] * h)
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Info
        cv2.putText(img, f"Frame: {frame_idx + 1}/{len(frames)}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(img, Path(csv_path).stem,
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        if paused:
            cv2.putText(img, "PAUSADO", (w-200, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.imshow("Animación de Seña", img)
        
        key = cv2.waitKey(speed if not paused else 0)
        
        if key == 27:  # ESC
            break
        elif key == ord('q'):  # Pasar al siguiente
            frame_idx = len(frames)
        elif key == ord(' '):  # Espacio para pausar
            paused = not paused
        elif key == ord('a'):  # Atrás
            frame_idx = max(0, frame_idx - 1)
        elif not paused:
            frame_idx += 1
    
    cv2.destroyAllWindows()

def main():
    """Visualiza todas las señas"""
    letras_dir = Path(DATA_DIR) / "letras"
    
    archivos = sorted(list(letras_dir.glob("*.csv")))
    
    if not archivos:
        print(f"❌ No hay archivos CSV en {letras_dir}")
        return
    
    print(f"📁 Encontradas {len(archivos)} señas")
    print()
    
    for csv_path in archivos:
        visualizar_seña(str(csv_path), speed=30)

if __name__ == "__main__":
    main()
    print("\n✅ Todas las señas reproducidas")