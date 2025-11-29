"""
train.py - Entrenamiento LSP v4.0 FUNCIONAL
- Modelo Estático: Letras + Números (augmented)
- Modelo Temporal: Top 15 señas PUCP (CNN+LSTM)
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

# Configurar paths
current_file = Path(__file__).resolve()
src_dir = current_file.parent.parent
project_root = src_dir.parent
sys.path.insert(0, str(project_root))

from config.settings import (
    DATA_DIR, MODELS_DIR,
    PUCP_DATASET_DIR, PUCP_DICT_PATH, PUCP_KEYPOINTS_DIR
)


# ============================================================================
# CARGADOR DE DATOS
# ============================================================================

class LSPDataLoader:
    """Carga datos con prioridad a augmented"""
    
    def __init__(self):
        self.data_dir = Path(DATA_DIR)
        self.pucp_base = Path(PUCP_DATASET_DIR)
        self.pucp_keypoints = Path(PUCP_KEYPOINTS_DIR)
        self.dict_path = Path(PUCP_DICT_PATH)
        
        # Top 15 señas más comunes (según tu train_top15.py exitoso)
        self.top_15_classes = [
            'comer', 'tú', 'porcentaje', 'sí', 'cuánto', 'bien', 'yo',
            'dos', 'proteína', 'G-R', 'hermano', 'pensar', 'cero', 
            'cien', 'emoción'
        ]
    
    def load_static_signs(self, mode="letras"):
        """Carga letras/números (prioriza augmented)"""
        X, y = [], []
        
        # Priorizar augmented
        aug_path = self.data_dir / f"{mode}_augmented"
        data_path = aug_path if aug_path.exists() else self.data_dir / mode
        
        if not data_path.exists():
            print(f"⚠️  No existe: {data_path}")
            return np.array([]), np.array([])
        
        csv_files = list(data_path.glob("*.csv"))
        print(f"\n📁 Cargando {mode.upper()}")
        print(f"   Directorio: {data_path.name}")
        print(f"   Archivos: {len(csv_files)}")
        
        if len(csv_files) == 0:
            return np.array([]), np.array([])
        
        for csv_file in csv_files:
            label = csv_file.stem.replace("_augmented", "")
            
            try:
                data = np.loadtxt(csv_file, delimiter=",")
                if data.ndim == 1:
                    data = np.expand_dims(data, axis=0)
                
                if data.shape[1] != 63:
                    continue
                
                for frame in data:
                    X.append(frame)
                    y.append(label)
                
                print(f"   ✓ {label}: {len(data)} frames")
                
            except Exception as e:
                print(f"   ✗ Error: {csv_file.name}")
        
        print(f"   Total: {len(X)} muestras, {len(set(y))} clases")
        return np.array(X), np.array(y)
    
    def load_top15_sequences(self, max_samples_per_class=100, min_frames=3, max_frames=50):
        """Carga SOLO las 15 señas más comunes del PUCP"""
        
        if not self.dict_path.exists():
            print(f"⚠️  dict.json no encontrado: {self.dict_path}")
            return [], []
        
        print(f"\n📁 Cargando TOP 15 SEÑAS PUCP")
        
        with open(self.dict_path, 'r', encoding='utf-8') as f:
            dictionary = json.load(f)
        
        print(f"   Total palabras en dict: {len(dictionary)}")
        
        sequences = []
        labels = []
        stats = {
            'pkl_procesados': 0,
            'pkl_no_encontrados': 0,
            'secuencias_validas': 0,
            'secuencias_invalidas': 0,
            'clases_top15_encontradas': set()
        }
        
        for gloss_id, gloss_data in dictionary.items():
            gloss_name = gloss_data['gloss']
            
            # Filtrar SOLO Top 15
            if gloss_name not in self.top_15_classes:
                continue
            
            instances = gloss_data['instances'][:max_samples_per_class]
            loaded_for_class = 0
            
            for instance in instances:
                keypoints_rel_path = instance['keypoints_path']
                
                # Extraer ruta después de "pkl/"
                if '/pkl/' not in keypoints_rel_path:
                    continue
                
                rel_after_pkl = keypoints_rel_path.split('/pkl/')[-1]
                pkl_path = self.pucp_keypoints / rel_after_pkl
                
                if not pkl_path.exists():
                    stats['pkl_no_encontrados'] += 1
                    continue
                
                try:
                    with open(pkl_path, 'rb') as f:
                        keypoints_data = pickle.load(f)
                    
                    stats['pkl_procesados'] += 1
                    
                    # Extraer secuencia
                    sequence = self._extract_hand_sequence_correct(keypoints_data)
                    
                    if sequence is not None and len(sequence) > 0:
                        # Validar longitud
                        if min_frames <= len(sequence) <= max_frames:
                            sequences.append(sequence)
                            labels.append(gloss_name)
                            loaded_for_class += 1
                            stats['secuencias_validas'] += 1
                            stats['clases_top15_encontradas'].add(gloss_name)
                        else:
                            stats['secuencias_invalidas'] += 1
                    else:
                        stats['secuencias_invalidas'] += 1
                    
                except Exception as e:
                    print(f"   ✗ Error en {pkl_path.name}: {e}")
            
            if loaded_for_class > 0:
                print(f"   ✓ {gloss_name}: {loaded_for_class} secuencias")
        
        print(f"\n   📊 Estadísticas:")
        print(f"      • Secuencias válidas: {stats['secuencias_validas']}")
        print(f"      • Secuencias inválidas: {stats['secuencias_invalidas']}")
        print(f"      • PKL procesados: {stats['pkl_procesados']}")
        print(f"      • PKL no encontrados: {stats['pkl_no_encontrados']}")
        print(f"      • Clases Top 15 encontradas: {len(stats['clases_top15_encontradas'])}/15")
        print(f"      • Clases: {sorted(stats['clases_top15_encontradas'])}")
        
        return sequences, labels
    
    def _extract_hand_sequence_correct(self, keypoints_data):
        """
        Extrae secuencia de manos del formato PUCP REAL
        
        Formato: Lista de dicts por frame
        [
            {
                'right_hand': {'x': [21 valores], 'y': [21 valores]},
                'left_hand': {'x': [21 valores], 'y': [21 valores]},
                'pose': {...},
                'face': {...}
            },
            ...
        ]
        """
        try:
            # Verificar que sea lista
            if not isinstance(keypoints_data, list):
                return None
            
            if len(keypoints_data) == 0:
                return None
            
            # Verificar primer elemento
            first_item = keypoints_data[0]
            if not isinstance(first_item, dict):
                return None
            
            # Extraer frames
            frames = []
            
            for frame_dict in keypoints_data:
                # Buscar mano (priorizar derecha)
                hand_dict = None
                
                if 'right_hand' in frame_dict and frame_dict['right_hand'] is not None:
                    hand_dict = frame_dict['right_hand']
                elif 'left_hand' in frame_dict and frame_dict['left_hand'] is not None:
                    hand_dict = frame_dict['left_hand']
                
                # Si no hay mano en este frame, saltar
                if hand_dict is None:
                    continue
                
                # Verificar que sea dict con claves 'x' y 'y'
                if not isinstance(hand_dict, dict):
                    continue
                
                if 'x' not in hand_dict or 'y' not in hand_dict:
                    continue
                
                # Extraer coordenadas x, y
                x_coords = hand_dict['x']
                y_coords = hand_dict['y']
                
                # Convertir a listas si no lo son
                if not isinstance(x_coords, list):
                    continue
                if not isinstance(y_coords, list):
                    continue
                
                # Verificar que tengan 21 landmarks
                if len(x_coords) != 21 or len(y_coords) != 21:
                    continue
                
                # Construir array (21, 3) con z=0
                hand_landmarks = np.zeros((21, 3), dtype=np.float32)
                hand_landmarks[:, 0] = x_coords  # x
                hand_landmarks[:, 1] = y_coords  # y
                hand_landmarks[:, 2] = 0.0       # z (no disponible, usar 0)
                
                # Flatten a (63,)
                frames.append(hand_landmarks.flatten())
            
            # Retornar secuencia si hay frames válidos
            if len(frames) > 0:
                return np.array(frames, dtype=np.float32)
            
            return None
        
        except Exception as e:
            # Debug: descomentar para ver errores
            # print(f"Error extrayendo secuencia: {e}")
            return None


# ============================================================================
# MODELOS
# ============================================================================

class LSPModels:
    """Constructor de modelos estáticos y temporales"""
    
    def __init__(self):
        self.models_dir = Path(MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def build_static_model(self, num_letras, num_numeros):
        """Modelo estático con 2 cabezas (Letras + Números)"""
        
        inputs = tf.keras.layers.Input(shape=(63,), name="static_input")
        
        x = tf.keras.layers.Dense(128, activation='relu',
                                  kernel_regularizer=tf.keras.regularizers.l2(0.001))(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(0.4)(x)
        
        x = tf.keras.layers.Dense(64, activation='relu',
                                  kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        
        output_letras = tf.keras.layers.Dense(num_letras, activation='softmax',
                                               name='output_letras')(x)
        
        output_numeros = tf.keras.layers.Dense(num_numeros, activation='softmax',
                                                name='output_numeros')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=[output_letras, output_numeros],
                              name="LSP_Static_v4")
        
        return model
    
    def build_temporal_cnn_lstm(self, num_classes, max_length=50):
        """Modelo temporal CNN+LSTM (igual a tu train_top15.py exitoso)"""
        
        inputs = tf.keras.layers.Input(shape=(max_length, 63), name="temporal_input")
        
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
        
        # LSTM bidireccional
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
        
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax',
                                        name='output_palabras')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs,
                              name="LSP_Temporal_Top15")
        
        return model


# ============================================================================
# ENTRENADOR
# ============================================================================

class LSPTrainer:
    """Entrenador unificado"""
    
    def __init__(self):
        self.models_dir = Path(MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.encoders = {}
        self.builder = LSPModels()
    
    def train_static(self, X_letras, y_letras, X_numeros, y_numeros, epochs=100):
        """Entrena modelo estático (Letras + Números)"""
        
        print("\n" + "="*70)
        print("🎓 ENTRENANDO MODELO ESTÁTICO")
        print("="*70)
        
        encoder_letras = LabelEncoder()
        y_letras_enc = encoder_letras.fit_transform(y_letras)
        self.encoders['letras'] = encoder_letras
        
        encoder_numeros = LabelEncoder()
        y_numeros_enc = encoder_numeros.fit_transform(y_numeros)
        self.encoders['numeros'] = encoder_numeros
        
        print(f"✓ Letras: {len(encoder_letras.classes_)} clases")
        print(f"✓ Números: {len(encoder_numeros.classes_)} clases")
        
        X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
            X_letras, y_letras_enc, test_size=0.2, stratify=y_letras_enc, random_state=42
        )
        
        X_train_n, X_test_n, y_train_n, y_test_n = train_test_split(
            X_numeros, y_numeros_enc, test_size=0.2, stratify=y_numeros_enc, random_state=42
        )
        
        X_train = np.vstack([X_train_l, X_train_n])
        X_test = np.vstack([X_test_l, X_test_n])
        
        y_train = {
            'output_letras': np.concatenate([y_train_l, np.zeros(len(y_train_n), dtype=int)]),
            'output_numeros': np.concatenate([np.zeros(len(y_train_l), dtype=int), y_train_n])
        }
        
        y_test = {
            'output_letras': np.concatenate([y_test_l, np.zeros(len(y_test_n), dtype=int)]),
            'output_numeros': np.concatenate([np.zeros(len(y_test_l), dtype=int), y_test_n])
        }
        
        static_model = self.builder.build_static_model(
            len(encoder_letras.classes_),
            len(encoder_numeros.classes_)
        )
        
        static_model.compile(
            optimizer=tf.keras.optimizers.Adam(0.0005),
            loss={
                'output_letras': 'sparse_categorical_crossentropy',
                'output_numeros': 'sparse_categorical_crossentropy'
            },
            loss_weights={'output_letras': 1.0, 'output_numeros': 1.0},
            metrics=['accuracy']
        )
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=20, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6, verbose=1
            )
        ]
        
        print(f"\n🚀 Entrenando {epochs} épocas...\n")
        
        history = static_model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        results = static_model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✅ Accuracy Letras:  {results[3]*100:.2f}%")
        print(f"✅ Accuracy Números: {results[4]*100:.2f}%")
        
        static_path = self.models_dir / "lsp_static_v4.h5"
        static_model.save(str(static_path))
        print(f"💾 Guardado: {static_path}")
        
        return static_model, history
    
    def train_temporal_top15(self, sequences, labels, max_length=50, epochs=300):
        """Entrena modelo temporal con Top 15 (misma config que train_top15.py)"""
        
        print("\n" + "="*70)
        print("🎓 ENTRENANDO MODELO TEMPORAL (TOP 15)")
        print("="*70)
        
        if len(sequences) < 50:
            print(f"❌ Muy pocas secuencias: {len(sequences)}")
            return None, None
        
        encoder_palabras = LabelEncoder()
        y_enc = encoder_palabras.fit_transform(labels)
        self.encoders['palabras'] = encoder_palabras
        
        print(f"✓ Clases: {len(encoder_palabras.classes_)}")
        print(f"✓ Secuencias: {len(sequences)}")
        
        class_counts = Counter(labels)
        print(f"\n📊 Distribución:")
        for cls in sorted(encoder_palabras.classes_):
            print(f"   • {cls}: {class_counts[cls]} muestras")
        
        X_padded = tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=max_length, padding='post', dtype='float32', value=0.0
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_padded, y_enc, test_size=0.2, stratify=y_enc, random_state=42
        )
        
        print(f"\n✓ Train: {len(X_train)} | Test: {len(X_test)}")
        
        temporal_model = self.builder.build_temporal_cnn_lstm(
            len(encoder_palabras.classes_),
            max_length
        )
        
        temporal_model.compile(
            optimizer=tf.keras.optimizers.Adam(0.0002),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_accuracy', patience=40, restore_best_weights=True,
                verbose=1, mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=15, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                str(self.models_dir / "best_temporal_top15.h5"),
                monitor='val_accuracy', save_best_only=True, verbose=1
            )
        ]
        
        print(f"\n🚀 Entrenando hasta {epochs} épocas...\n")
        
        history = temporal_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=16,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        best_model = tf.keras.models.load_model(
            str(self.models_dir / "best_temporal_top15.h5")
        )
        
        loss, acc = best_model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✅ Accuracy Top 15: {acc*100:.2f}%")
        print(f"✅ Loss: {loss:.4f}")
        
        temporal_path = self.models_dir / "lsp_temporal_top15.h5"
        best_model.save(str(temporal_path))
        print(f"💾 Guardado: {temporal_path}")
        
        return best_model, history
    
    def save_encoders_and_metadata(self):
        """Guarda encoders y metadata"""
        
        encoders_path = self.models_dir / "label_encoders_v4.pkl"
        with open(encoders_path, 'wb') as f:
            pickle.dump(self.encoders, f)
        
        metadata = {
            'num_letras': len(self.encoders['letras'].classes_) if 'letras' in self.encoders else 0,
            'num_numeros': len(self.encoders['numeros'].classes_) if 'numeros' in self.encoders else 0,
            'num_palabras': len(self.encoders['palabras'].classes_) if 'palabras' in self.encoders else 0,
            'classes_letras': list(self.encoders['letras'].classes_) if 'letras' in self.encoders else [],
            'classes_numeros': list(self.encoders['numeros'].classes_) if 'numeros' in self.encoders else [],
            'classes_palabras': list(self.encoders['palabras'].classes_) if 'palabras' in self.encoders else []
        }
        
        metadata_path = self.models_dir / "model_metadata_v4.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 Encoders: {encoders_path}")
        print(f"💾 Metadata: {metadata_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Pipeline completo"""
    
    print("\n" + "="*70)
    print("🚀 ENTRENAMIENTO LSP v4.0")
    print("="*70)
    
    loader = LSPDataLoader()
    
    X_letras, y_letras = loader.load_static_signs("letras")
    X_numeros, y_numeros = loader.load_static_signs("numeros")
    sequences, labels = loader.load_top15_sequences(max_samples_per_class=100)
    
    print("\n" + "="*70)
    print("📊 RESUMEN DE DATOS")
    print("="*70)
    print(f"🔤 Letras:  {len(X_letras):6d} muestras, {len(set(y_letras))} clases")
    print(f"🔢 Números: {len(X_numeros):6d} muestras, {len(set(y_numeros))} clases")
    print(f"💬 Top 15:  {len(sequences):6d} secuencias, {len(set(labels))} clases")
    print("="*70)
    
    if X_letras.size == 0 and X_numeros.size == 0:
        print("\n❌ ERROR: No hay datos de letras ni números")
        return
    
    trainer = LSPTrainer()
    
    # Modelo Estático
    if X_letras.size > 0 and X_numeros.size > 0:
        trainer.train_static(X_letras, y_letras, X_numeros, y_numeros, epochs=100)
    
    # Modelo Temporal
    if len(sequences) >= 50:
        trainer.train_temporal_top15(sequences, labels, max_length=50, epochs=300)
    else:
        print(f"\n⚠️  Saltando temporal (solo {len(sequences)} secuencias)")
        print(f"     Se necesitan al menos 50 secuencias")
    
    trainer.save_encoders_and_metadata()
    
    print("\n" + "="*70)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*70)
    print("\n📦 Modelos:")
    print("   • lsp_static_v4.h5")
    if len(sequences) >= 50:
        print("   • lsp_temporal_top15.h5")
    print("   • label_encoders_v4.pkl")
    print("   • model_metadata_v4.json")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()