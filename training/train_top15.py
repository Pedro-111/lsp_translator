"""
train_top15.py - Entrenamiento con las 15 señas más comunes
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

class Top15Trainer:
    def __init__(self):
        self.models_dir = Path(MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # LAS 15 SEÑAS MÁS COMUNES (30+ instancias cada una)
        self.top_15_classes = [
            'comer', 'tú', 'porcentaje', 'sí', 'cuánto', 'bien', 'yo',
            'dos', 'proteína', 'G-R', 'hermano', 'pensar', 'cero', 
            'cien', 'emoción'
        ]
    
    def load_top15_data(self):
        """Carga solo las 15 señas más comunes"""
        print("🎯 CARGANDO TOP 15 SEÑAS MÁS COMUNES")
        print("="*50)
        
        loader = LSPDataLoader()
        sequences, labels = loader.load_pucp_sequences(max_samples_per_class=100)
        
        if len(sequences) == 0:
            print("❌ No hay secuencias cargadas")
            return [], []
        
        # Filtrar SOLO las 15 clases top
        filtered_sequences = []
        filtered_labels = []
        
        for seq, label in zip(sequences, labels):
            if label in self.top_15_classes:
                filtered_sequences.append(seq)
                filtered_labels.append(label)
        
        # Estadísticas
        final_counts = Counter(filtered_labels)
        total_sequences = len(filtered_sequences)
        
        print(f"✅ DATOS TOP 15:")
        print(f"   • Secuencias totales: {total_sequences}")
        print(f"   • Clases: {len(final_counts)}")
        print(f"   • Distribución:")
        
        for cls in self.top_15_classes:
            count = final_counts.get(cls, 0)
            print(f"      - {cls}: {count} muestras")
        
        return filtered_sequences, filtered_labels
    
    def build_cnn_lstm_model(self, num_classes, max_length=50):
        """Modelo CNN + LSTM optimizado para pocas clases"""
        
        inputs = tf.keras.layers.Input(shape=(max_length, 63))
        
        # Reshape para CNN: (frames, 21, 3)
        x = tf.keras.layers.Reshape((max_length, 21, 3))(inputs)
        
        # CNN para características espaciales
        x = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Conv1D(32, 3, activation='relu', padding='same')
        )(x)
        x = tf.keras.layers.TimeDistributed(tf.keras.layers.BatchNormalization())(x)
        x = tf.keras.layers.TimeDistributed(tf.keras.layers.MaxPooling1D(2))(x)
        x = tf.keras.layers.TimeDistributed(tf.keras.layers.Dropout(0.3))(x)
        
        x = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same')
        )(x)
        x = tf.keras.layers.TimeDistributed(tf.keras.layers.BatchNormalization())(x)
        x = tf.keras.layers.TimeDistributed(tf.keras.layers.GlobalAveragePooling1D())(x)
        
        # LSTM para características temporales
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.3)
        )(x)
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(32, dropout=0.3)
        )(x)
        
        # Capas densas
        x = tf.keras.layers.Dense(128, activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.4)(x)
        
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def train_top15_model(self, sequences, labels, max_length=50, epochs=300):
        """Entrena modelo con las 15 señas top"""
        
        if len(sequences) < 100:
            print("❌ Muy pocas secuencias para entrenar")
            return None
        
        # Codificar labels
        encoder = LabelEncoder()
        y_enc = encoder.fit_transform(labels)
        
        print(f"\n🎯 CONFIGURACIÓN DE ENTRENAMIENTO TOP 15:")
        print(f"   • Clases: {len(encoder.classes_)}")
        print(f"   • Secuencias: {len(sequences)}")
        print(f"   • Balance: {dict(Counter(labels))}")
        
        # Padding
        X_padded = tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=max_length, padding='post', dtype='float32', value=0.0
        )
        
        # Split estratificado
        X_train, X_test, y_train, y_test = train_test_split(
            X_padded, y_enc, test_size=0.2, stratify=y_enc, random_state=42
        )
        
        print(f"   • Training: {len(X_train)} muestras")
        print(f"   • Test: {len(X_test)} muestras")
        
        # Modelo CNN + LSTM
        model = self.build_cnn_lstm_model(len(encoder.classes_), max_length)
        
        # Compilación con learning rate bajo
        model.compile(
            optimizer=tf.keras.optimizers.Adam(0.0002),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks agresivos
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=40,
                restore_best_weights=True,
                verbose=1,
                mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=15,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(self.models_dir / "best_top15_model.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print(f"\n🚀 INICIANDO ENTRENAMIENTO TOP 15...")
        print(f"   • Épocas máximas: {epochs}")
        print(f"   • Batch size: 16")
        print(f"   • Arquitectura: CNN + LSTM Bidireccional")
        print(f"   • Learning rate: 0.0002")
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=16,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Evaluación final con el mejor modelo
        best_model = tf.keras.models.load_model(str(self.models_dir / "best_top15_model.h5"))
        loss, acc = best_model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\n🎉 RESULTADO FINAL TOP 15:")
        print(f"   • Accuracy: {acc*100:.2f}%")
        print(f"   • Loss: {loss:.4f}")
        
        # Guardar modelo final
        self._save_model(best_model, encoder, sequences, labels)
        
        return best_model, history, encoder
    
    def _save_model(self, model, encoder, sequences, labels):
        """Guarda modelo y metadata"""
        
        model_path = self.models_dir / "lsp_temporal_top15.h5"
        model.save(str(model_path))
        
        encoder_path = self.models_dir / "temporal_encoder_top15.pkl"
        with open(encoder_path, 'wb') as f:
            pickle.dump(encoder, f)
        
        # Metadata detallada
        metadata = {
            'classes': list(encoder.classes_),
            'num_classes': len(encoder.classes_),
            'total_sequences': len(sequences),
            'class_distribution': dict(Counter(labels)),
            'input_shape': model.input_shape,
            'model_type': 'temporal_top15_cnn_lstm',
            'top_15_selected': self.top_15_classes
        }
        
        metadata_path = self.models_dir / "temporal_metadata_top15.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 MODELO TOP 15 GUARDADO:")
        print(f"   • Modelo: {model_path}")
        print(f"   • Encoder: {encoder_path}")
        print(f"   • Metadata: {metadata_path}")
        
        # Mostrar clases finales
        print(f"\n📋 15 SEÑAS RECONOCIBLES:")
        class_counts = Counter(labels)
        for i, cls in enumerate(encoder.classes_):
            count = class_counts.get(cls, 0)
            print(f"   {i+1:2d}. {cls} ({count} muestras)")

def main():
    print("\n" + "="*70)
    print("🎯 ENTRENAMIENTO TOP 15 - SEÑAS MÁS COMUNES")
    print("="*70)
    
    trainer = Top15Trainer()
    
    # Cargar datos top 15
    sequences, labels = trainer.load_top15_data()
    
    if len(sequences) >= 100:
        print(f"\n✅ Datos suficientes: {len(sequences)} secuencias")
        model, history, encoder = trainer.train_top15_model(sequences, labels)
        
        if history:
            final_acc = history.history['val_accuracy'][-1] if 'val_accuracy' in history.history else 0
            print(f"\n🎊 ENTRENAMIENTO COMPLETADO")
            print(f"   • Mejor accuracy de validación: {final_acc*100:.2f}%")
    else:
        print(f"❌ Insuficientes datos: {len(sequences)} secuencias")

if __name__ == "__main__":
    main()