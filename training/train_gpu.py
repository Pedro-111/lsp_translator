"""
train_focused.py - Entrenamiento con clases bien representadas
"""

import os
import sys
from pathlib import Path
import numpy as np
import pickle
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from collections import Counter

# Configuración de paths
current_file = Path(__file__).resolve()
src_dir = current_file.parent.parent
project_root = src_dir.parent
sys.path.insert(0, str(project_root))

from config.settings import DATA_DIR, MODELS_DIR
from src.training.train import LSPDataLoader

class FocusedTemporalTrainer:
    def __init__(self):
        self.models_dir = Path(MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
    def load_focused_data(self, min_samples=20):
        """Carga solo clases con mínimo de muestras"""
        print(f"\n🎯 CARGANDO CLASES CON MÍNIMO {min_samples} MUESTRAS")
        
        loader = LSPDataLoader()
        sequences, labels = loader.load_pucp_sequences(max_samples_per_class=100)
        
        if len(sequences) == 0:
            print("❌ No hay secuencias cargadas")
            return [], []
        
        # Filtrar por clases con suficientes muestras
        label_counts = Counter(labels)
        valid_classes = [cls for cls, count in label_counts.items() if count >= min_samples]
        
        print(f"📊 Clases válidas: {len(valid_classes)} de {len(label_counts)}")
        
        # Filtrar secuencias
        filtered_sequences = []
        filtered_labels = []
        
        for seq, label in zip(sequences, labels):
            if label in valid_classes:
                filtered_sequences.append(seq)
                filtered_labels.append(label)
        
        # Estadísticas finales
        final_counts = Counter(filtered_labels)
        print(f"\n✅ DATOS FILTRADOS:")
        print(f"   • Secuencias: {len(filtered_sequences)}")
        print(f"   • Clases: {len(final_counts)}")
        print(f"   • Distribución:")
        for cls, count in final_counts.most_common(10):
            print(f"      - {cls}: {count} muestras")
        
        return filtered_sequences, filtered_labels
    
    def build_optimized_model(self, num_classes, max_length=50):
        """Modelo optimizado para pocas clases"""
        
        inputs = tf.keras.layers.Input(shape=(max_length, 63))
        
        # Normalización de entrada
        x = tf.keras.layers.BatchNormalization()(inputs)
        
        # Capa masking para secuencias variables
        mask = tf.keras.layers.Masking(mask_value=0.0)(x)
        
        # LSTM bidireccional simple pero efectivo
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.3)
        )(mask)
        
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(32, dropout=0.3)
        )(x)
        
        # Capas densas optimizadas
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.4)(x)
        
        x = tf.keras.layers.Dense(32, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        
        # Salida
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        return model
    
    def train_focused_model(self, sequences, labels, max_length=50, epochs=200):
        """Entrena modelo con clases seleccionadas"""
        
        if len(sequences) < 50:
            print("❌ Muy pocas secuencias para entrenar")
            return None
        
        # Codificar labels
        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(labels)
        
        print(f"\n🎯 CONFIGURACIÓN DE ENTRENAMIENTO:")
        print(f"   • Clases: {len(encoder.classes_)}")
        print(f"   • Secuencias: {len(sequences)}")
        print(f"   • Distribución balanceada")
        
        # Padding de secuencias
        X_padded = tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=max_length, padding='post', dtype='float32', value=0.0
        )
        
        # Split de datos CON estratificación
        X_train, X_test, y_train, y_test = train_test_split(
            X_padded, y_enc, test_size=0.2, stratify=y_enc, random_state=42
        )
        
        print(f"   • Training: {len(X_train)} muestras")
        print(f"   • Test: {len(X_test)} muestras")
        
        # Modelo
        model = self.build_optimized_model(len(encoder.classes_), max_length)
        
        # Compilación con learning rate más bajo
        model.compile(
            optimizer=tf.keras.optimizers.Adam(0.0003),  # Reducido
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks mejorados
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy', 
                patience=25, 
                restore_best_weights=True, 
                verbose=1,
                min_delta=0.001
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=12, 
                min_lr=1e-7, 
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(self.models_dir / "best_temporal_model.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print(f"\n🚀 INICIANDO ENTRENAMIENTO...")
        print(f"   • Épocas: {epochs}")
        print(f"   • Batch size: 16")
        print(f"   • Paciencia early stopping: 25 épocas")
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),  # Validation explícito
            epochs=epochs,
            batch_size=16,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluación final
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✅ RESULTADO FINAL:")
        print(f"   • Accuracy: {acc*100:.2f}%")
        print(f"   • Loss: {loss:.4f}")
        
        # Guardar modelo
        self._save_model(model, encoder, sequences, labels)
        
        return model, history, encoder
    
    def _save_model(self, model, encoder, sequences, labels):
        """Guarda modelo y metadata"""
        
        model_path = self.models_dir / "lsp_temporal_focused.h5"
        model.save(str(model_path))
        
        encoder_path = self.models_dir / "temporal_encoder_focused.pkl"
        with open(encoder_path, 'wb') as f:
            pickle.dump(encoder, f)
        
        # Metadata detallada
        metadata = {
            'classes': list(encoder.classes_),
            'num_classes': len(encoder.classes_),
            'total_sequences': len(sequences),
            'class_distribution': dict(Counter(labels)),
            'input_shape': model.input_shape,
            'model_type': 'temporal_focused'
        }
        
        metadata_path = self.models_dir / "temporal_metadata_focused.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 MODELO GUARDADO:")
        print(f"   • Modelo: {model_path}")
        print(f"   • Encoder: {encoder_path}")
        print(f"   • Metadata: {metadata_path}")
        
        # Mostrar clases entrenadas
        print(f"\n📋 CLASES ENTRENADAS ({len(encoder.classes_)}):")
        for i, cls in enumerate(encoder.classes_):
            print(f"   {i+1:2d}. {cls}")

def main():
    print("\n" + "="*70)
    print("🎯 ENTRENAMIENTO FOCALIZADO - CLASES CON 20+ MUESTRAS")
    print("="*70)
    
    trainer = FocusedTemporalTrainer()
    
    # Probar diferentes umbrales
    min_samples_options = [20, 15, 10]
    
    for min_samples in min_samples_options:
        print(f"\n{'='*50}")
        print(f"🔍 PROBANDO CON MÍNIMO {min_samples} MUESTRAS")
        print(f"{'='*50}")
        
        sequences, labels = trainer.load_focused_data(min_samples=min_samples)
        
        if len(sequences) >= 100:  # Mínimo razonable
            print(f"✅ Suficientes datos con mínimo {min_samples}")
            model, history, encoder = trainer.train_focused_model(sequences, labels)
            
            # Verificar si el resultado es bueno
            if history and history.history['val_accuracy'][-1] > 0.5:
                print(f"🎉 ¡Éxito! Modelo entrenado con {min_samples} muestras mínimas")
                break
            else:
                print(f"⚠️  Accuracy bajo, probando con menos muestras...")
        else:
            print(f"❌ Insuficientes datos con mínimo {min_samples}")

if __name__ == "__main__":
    main()