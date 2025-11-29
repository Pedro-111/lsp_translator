"""
augmentation.py - Aumenta datos para letras, palabras/señas Y números
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import csv
from pathlib import Path
from config.settings import DATA_DIR
import math

class HandLandmarkAugmentor:
    """Aumenta datos manteniendo validez biomecánica"""
    
    def __init__(self):
        self.wrist_idx = 0
        
    def add_gaussian_noise(self, landmarks, std=0.01):
        """Ruido gaussiano (variación natural)"""
        return landmarks + np.random.normal(0, std, landmarks.shape)
    
    def rotate_hand_2d(self, landmarks, angle_deg):
        """Rota la mano alrededor de la muñeca"""
        landmarks = landmarks.reshape(21, 3)
        wrist = landmarks[self.wrist_idx]
        
        angle_rad = math.radians(angle_deg)
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        for i in range(len(landmarks)):
            if i == self.wrist_idx:
                continue
            
            x, y = landmarks[i, 0] - wrist[0], landmarks[i, 1] - wrist[1]
            landmarks[i, 0] = wrist[0] + (x * cos_a - y * sin_a)
            landmarks[i, 1] = wrist[1] + (x * sin_a + y * cos_a)
        
        return landmarks.flatten()
    
    def scale_hand(self, landmarks, scale_factor):
        """Escala la mano"""
        landmarks = landmarks.reshape(21, 3)
        wrist = landmarks[self.wrist_idx]
        
        for i in range(len(landmarks)):
            if i == self.wrist_idx:
                continue
            
            landmarks[i, 0] = wrist[0] + (landmarks[i, 0] - wrist[0]) * scale_factor
            landmarks[i, 1] = wrist[1] + (landmarks[i, 1] - wrist[1]) * scale_factor
            landmarks[i, 2] *= scale_factor
        
        return landmarks.flatten()
    
    def translate_hand(self, landmarks, dx, dy):
        """Desplaza la mano"""
        landmarks = landmarks.reshape(21, 3)
        landmarks[:, 0] += dx
        landmarks[:, 1] += dy
        landmarks = np.clip(landmarks, 0, 1)
        return landmarks.flatten()
    
    def add_z_noise(self, landmarks, std=0.05):
        """Variación en profundidad (Z)"""
        landmarks = landmarks.reshape(21, 3)
        landmarks[:, 2] += np.random.normal(0, std, 21)
        landmarks[:, 2] = np.clip(landmarks[:, 2], -1, 1)
        return landmarks.flatten()
    
    def augment_frame(self, landmarks, mode="letras"):
        """
        Genera variación de un frame
        mode: 'letras', 'palabras' o 'numeros'
        """
        aug = landmarks.copy()
        
        # Para PALABRAS: augmentaciones más suaves (no romper secuencia temporal)
        if mode == "palabras":
            if np.random.rand() > 0.5:
                aug = self.add_gaussian_noise(aug, std=0.005)  # Más suave
            
            if np.random.rand() > 0.6:
                angle = np.random.uniform(-5, 5)  # Rotación menor
                aug = self.rotate_hand_2d(aug, angle)
            
            if np.random.rand() > 0.6:
                scale = np.random.uniform(0.97, 1.03)  # Escala menor
                aug = self.scale_hand(aug, scale)
            
            if np.random.rand() > 0.6:
                dx = np.random.uniform(-0.03, 0.03)
                dy = np.random.uniform(-0.03, 0.03)
                aug = self.translate_hand(aug, dx, dy)
            
            if np.random.rand() > 0.6:
                aug = self.add_z_noise(aug, std=0.02)
        
        # Para NÚMEROS: augmentaciones moderadas (estáticos pero con variación)
        elif mode == "numeros":
            if np.random.rand() > 0.5:
                aug = self.add_gaussian_noise(aug, std=0.007)  # Moderado
            
            if np.random.rand() > 0.5:
                angle = np.random.uniform(-8, 8)  # Rotación moderada
                aug = self.rotate_hand_2d(aug, angle)
            
            if np.random.rand() > 0.5:
                scale = np.random.uniform(0.96, 1.04)  # Escala moderada
                aug = self.scale_hand(aug, scale)
            
            if np.random.rand() > 0.5:
                dx = np.random.uniform(-0.04, 0.04)
                dy = np.random.uniform(-0.04, 0.04)
                aug = self.translate_hand(aug, dx, dy)
            
            if np.random.rand() > 0.5:
                aug = self.add_z_noise(aug, std=0.025)
        
        # Para LETRAS: augmentaciones normales
        else:
            if np.random.rand() > 0.5:
                aug = self.add_gaussian_noise(aug, std=0.008)
            
            if np.random.rand() > 0.5:
                angle = np.random.uniform(-10, 10)
                aug = self.rotate_hand_2d(aug, angle)
            
            if np.random.rand() > 0.5:
                scale = np.random.uniform(0.95, 1.05)
                aug = self.scale_hand(aug, scale)
            
            if np.random.rand() > 0.5:
                dx = np.random.uniform(-0.05, 0.05)
                dy = np.random.uniform(-0.05, 0.05)
                aug = self.translate_hand(aug, dx, dy)
            
            if np.random.rand() > 0.5:
                aug = self.add_z_noise(aug, std=0.03)
        
        return np.clip(aug, 0, 1)

def augment_dataset(input_dir, output_dir, mode="letras", augmentations_per_sample=8):
    """
    Aumenta dataset completo
    mode: 'letras', 'palabras' o 'numeros'
    """
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    augmentor = HandLandmarkAugmentor()
    
    csv_files = list(input_path.glob("*.csv"))
    print(f"\n{'='*60}")
    print(f"📁 AUGMENTACIÓN DE {mode.upper()}")
    print(f"{'='*60}")
    print(f"Archivos: {len(csv_files)}")
    print(f"Factor: {augmentations_per_sample}x")
    print()
    
    total_original = 0
    total_augmented = 0
    
    for csv_file in csv_files:
        label = csv_file.stem
        
        # Leer frames originales
        frames = []
        with open(csv_file, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) == 63:
                    frames.append(np.array(row, dtype=np.float32))
        
        if not frames:
            continue
        
        output_file = output_path / f"{label}.csv"
        
        # Escribir originales + aumentados
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Originales
            for frame in frames:
                writer.writerow(frame)
            
            # Aumentados
            for frame in frames:
                for _ in range(augmentations_per_sample):
                    aug_frame = augmentor.augment_frame(frame, mode=mode)
                    writer.writerow(aug_frame)
        
        original_count = len(frames)
        augmented_count = len(frames) * (1 + augmentations_per_sample)
        
        total_original += original_count
        total_augmented += augmented_count
        
        print(f"✅ {label:30} {original_count:4} → {augmented_count:5} frames")
    
    print()
    print(f"{'='*60}")
    print(f"✅ RESUMEN")
    print(f"{'='*60}")
    print(f"Total original:  {total_original:6} frames")
    print(f"Total aumentado: {total_augmented:6} frames")
    print(f"Factor real:     {total_augmented/total_original:.1f}x")
    print(f"Ubicación:       {output_path}")
    print(f"{'='*60}\n")

def main():
    """Aumenta letras, palabras Y números"""
    
    # Aumentar LETRAS
    letras_dir = Path(DATA_DIR) / "letras"
    letras_aug_dir = Path(DATA_DIR) / "letras_augmented"
    
    if letras_dir.exists() and list(letras_dir.glob("*.csv")):
        augment_dataset(str(letras_dir), str(letras_aug_dir), 
                       mode="letras", augmentations_per_sample=8)
    else:
        print("⚠️  No hay letras para aumentar")
    
    # Aumentar PALABRAS
    palabras_dir = Path(DATA_DIR) / "palabras"
    palabras_aug_dir = Path(DATA_DIR) / "palabras_augmented"
    
    if palabras_dir.exists() and list(palabras_dir.glob("*.csv")):
        augment_dataset(str(palabras_dir), str(palabras_aug_dir), 
                       mode="palabras", augmentations_per_sample=5)
    else:
        print("⚠️  No hay palabras para aumentar")
    
    # Aumentar NÚMEROS
    numeros_dir = Path(DATA_DIR) / "numeros"
    numeros_aug_dir = Path(DATA_DIR) / "numeros_augmented"
    
    if numeros_dir.exists() and list(numeros_dir.glob("*.csv")):
        augment_dataset(str(numeros_dir), str(numeros_aug_dir), 
                       mode="numeros", augmentations_per_sample=7)
    else:
        print("⚠️  No hay números para aumentar")

if __name__ == "__main__":
    main()