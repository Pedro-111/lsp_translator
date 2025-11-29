"""
inspect_pucp.py - Inspecciona la estructura del dataset PUCP
Ayuda a diagnosticar problemas de carga de secuencias
"""

import sys
from pathlib import Path

current_file = Path(__file__).resolve()
project_root = current_file.parent.parent.parent
sys.path.insert(0, str(project_root))

import json
import pickle
import numpy as np
from collections import Counter

from config.settings import PUCP_DICT_PATH, PUCP_KEYPOINTS_DIR


def inspect_dict_json():
    """Inspecciona dict.json"""
    
    print("\n" + "="*70)
    print("📖 INSPECCIONANDO dict.json")
    print("="*70)
    
    if not PUCP_DICT_PATH.exists():
        print(f"❌ No existe: {PUCP_DICT_PATH}")
        return None
    
    with open(PUCP_DICT_PATH, 'r', encoding='utf-8') as f:
        dictionary = json.load(f)
    
    print(f"\n✅ Archivo cargado: {PUCP_DICT_PATH}")
    print(f"   Total de palabras: {len(dictionary)}")
    
    # Analizar estructura
    total_instances = 0
    glosses = []
    
    for gloss_id, gloss_data in dictionary.items():
        gloss_name = gloss_data['gloss']
        instances = gloss_data['instances']
        glosses.append(gloss_name)
        total_instances += len(instances)
    
    print(f"   Total de instancias: {total_instances}")
    
    # Palabras más frecuentes
    print(f"\n📊 Top 10 palabras:")
    gloss_counts = Counter([d['gloss'] for d in dictionary.values()])
    for gloss, count in gloss_counts.most_common(10):
        print(f"   • {gloss}: {count} instancias")
    
    return dictionary


def inspect_pkl_structure(dictionary, max_samples=5):
    """Inspecciona estructura de archivos PKL"""
    
    print("\n" + "="*70)
    print("🔍 INSPECCIONANDO ARCHIVOS PKL")
    print("="*70)
    
    if not PUCP_KEYPOINTS_DIR.exists():
        print(f"❌ No existe: {PUCP_KEYPOINTS_DIR}")
        return
    
    print(f"\n📁 Directorio: {PUCP_KEYPOINTS_DIR}")
    
    # Tomar primeras palabras
    sample_count = 0
    
    for gloss_id, gloss_data in list(dictionary.items())[:max_samples]:
        gloss_name = gloss_data['gloss']
        instances = gloss_data['instances']
        
        if not instances:
            continue
        
        # Tomar primera instancia
        instance = instances[0]
        keypoints_rel_path = instance['keypoints_path']
        
        # Construir ruta absoluta
        # dict.json: "./Data/AEC/Keypoints/pkl/ira_alegria/yo_1.pkl"
        # Estructura real: "Keypoints/Keypoints/pkl/ira_alegria/yo_1.pkl"
        # Extraer solo después de "pkl/"
        if '/pkl/' in keypoints_rel_path:
            rel_after_pkl = keypoints_rel_path.split('/pkl/')[-1]
            pkl_path = PUCP_KEYPOINTS_DIR / rel_after_pkl
        else:
            continue
        
        print(f"\n{'─'*70}")
        print(f"🏷️  PALABRA: {gloss_name}")
        print(f"{'─'*70}")
        print(f"   Ruta relativa: {keypoints_rel_path}")
        print(f"   Ruta absoluta: {pkl_path}")
        print(f"   Existe: {'✅' if pkl_path.exists() else '❌'}")
        
        if not pkl_path.exists():
            print(f"   ⚠️  Archivo no encontrado!")
            continue
        
        try:
            # Cargar PKL
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            print(f"\n   📦 Contenido del PKL:")
            print(f"      Tipo: {type(data)}")
            
            # Analizar según tipo
            if isinstance(data, dict):
                print(f"      Claves: {list(data.keys())}")
                
                for key, value in data.items():
                    if value is None:
                        print(f"      • {key}: None")
                    elif isinstance(value, np.ndarray):
                        print(f"      • {key}: array shape {value.shape}, dtype {value.dtype}")
                    elif isinstance(value, list):
                        print(f"      • {key}: list con {len(value)} elementos")
                        if len(value) > 0:
                            first = value[0]
                            if isinstance(first, np.ndarray):
                                print(f"         Primer elemento: array shape {first.shape}")
                            else:
                                print(f"         Primer elemento: {type(first)}")
                    else:
                        print(f"      • {key}: {type(value)}")
            
            elif isinstance(data, np.ndarray):
                print(f"      Array shape: {data.shape}")
                print(f"      Dtype: {data.dtype}")
            
            elif isinstance(data, list):
                print(f"      Lista con {len(data)} elementos")
                if len(data) > 0:
                    print(f"      Primer elemento: {type(data[0])}")
            
            else:
                print(f"      Formato desconocido: {type(data)}")
            
            # Intentar extraer secuencia
            print(f"\n   🧪 Intentando extraer secuencia...")
            sequence = extract_hand_sequence(data)
            
            if sequence is not None:
                print(f"      ✅ Secuencia extraída!")
                print(f"      Shape: {sequence.shape}")
                print(f"      Frames: {sequence.shape[0]}")
                print(f"      Features: {sequence.shape[1]}")
            else:
                print(f"      ❌ No se pudo extraer secuencia")
            
            sample_count += 1
            
        except Exception as e:
            print(f"   ❌ Error al cargar PKL: {e}")
    
    print(f"\n{'='*70}")
    print(f"✅ Inspeccionados: {sample_count} archivos PKL")
    print(f"{'='*70}\n")


def extract_hand_sequence(keypoints_data):
    """Intenta extraer secuencia de manos (misma lógica que train_v4.py)"""
    try:
        # Caso 1: Lista de dicts (formato PUCP real)
        if isinstance(keypoints_data, list) and len(keypoints_data) > 0:
            first_item = keypoints_data[0]
            
            # Si es lista de dicts con 'right_hand', 'left_hand'
            if isinstance(first_item, dict):
                frames = []
                
                for frame_data in keypoints_data:
                    # Priorizar mano derecha
                    hand = None
                    if 'right_hand' in frame_data and frame_data['right_hand'] is not None:
                        hand = frame_data['right_hand']
                    elif 'left_hand' in frame_data and frame_data['left_hand'] is not None:
                        hand = frame_data['left_hand']
                    
                    if hand is not None:
                        # Convertir a numpy si es lista
                        if isinstance(hand, list):
                            hand = np.array(hand)
                        
                        # Validar dimensiones: (21, 3) o (21, 2)
                        if isinstance(hand, np.ndarray):
                            if hand.shape == (21, 3):
                                frames.append(hand.flatten())  # 63 features
                            elif hand.shape == (21, 2):
                                # Añadir coordenada z=0
                                hand_3d = np.zeros((21, 3))
                                hand_3d[:, :2] = hand
                                frames.append(hand_3d.flatten())
                            elif hand.ndim == 1 and hand.shape[0] == 63:
                                frames.append(hand)
                
                if len(frames) > 0:
                    return np.array(frames)
        
        # Caso 2: Diccionario con claves
        elif isinstance(keypoints_data, dict):
            hand_data = None
            
            if 'right_hand' in keypoints_data and keypoints_data['right_hand'] is not None:
                hand_data = keypoints_data['right_hand']
            elif 'left_hand' in keypoints_data and keypoints_data['left_hand'] is not None:
                hand_data = keypoints_data['left_hand']
            else:
                return None
            
            if isinstance(hand_data, list):
                hand_data = np.array(hand_data)
            
            if hand_data.ndim == 3 and hand_data.shape[1] == 21 and hand_data.shape[2] == 3:
                sequence = hand_data.reshape(hand_data.shape[0], -1)
                return sequence
        
        # Caso 3: Array directo
        elif isinstance(keypoints_data, np.ndarray):
            if keypoints_data.ndim == 3 and keypoints_data.shape[1] == 21:
                return keypoints_data.reshape(keypoints_data.shape[0], -1)
        
        return None
    
    except Exception as e:
        print(f"      Error en extracción: {e}")
        return None


def suggest_fixes(dictionary):
    """Sugiere soluciones basadas en el análisis"""
    
    print("\n" + "="*70)
    print("💡 DIAGNÓSTICO Y SUGERENCIAS")
    print("="*70)
    
    # Contar PKL faltantes
    missing_count = 0
    total_count = 0
    
    for gloss_data in dictionary.values():
        for instance in gloss_data['instances']:
            total_count += 1
            keypoints_rel_path = instance['keypoints_path']
            
            if '/pkl/' in keypoints_rel_path:
                rel_after_pkl = keypoints_rel_path.split('/pkl/')[-1]
                pkl_path = PUCP_KEYPOINTS_DIR / rel_after_pkl
            else:
                missing_count += 1
                continue
            
            if not pkl_path.exists():
                missing_count += 1
    
    print(f"\n📊 Estadísticas:")
    print(f"   Total de instancias en dict.json: {total_count}")
    print(f"   Archivos PKL faltantes: {missing_count}")
    print(f"   Archivos PKL encontrados: {total_count - missing_count}")
    
    if missing_count > 0:
        print(f"\n⚠️  PROBLEMA: {missing_count} archivos PKL no encontrados")
        print(f"\n   Posibles causas:")
        print(f"   1. Las rutas en dict.json no coinciden con la estructura real")
        print(f"   2. Faltan archivos PKL por extraer del RAR")
        print(f"   3. El dataset está incompleto")
        print(f"\n   Soluciones:")
        print(f"   • Verificar que Keypoints.rar esté completamente extraído")
        print(f"   • Comprobar la estructura de carpetas en:")
        print(f"     {PUCP_KEYPOINTS_DIR}")
    else:
        print(f"\n✅ Todos los archivos PKL están presentes")
    
    print("="*70 + "\n")


def main():
    """Main"""
    
    print("\n" + "="*70)
    print("🔬 INSPECTOR DE DATASET PUCP")
    print("="*70)
    
    # Inspeccionar dict.json
    dictionary = inspect_dict_json()
    
    if dictionary is None:
        return
    
    # Inspeccionar PKL
    inspect_pkl_structure(dictionary, max_samples=5)
    
    # Sugerir soluciones
    suggest_fixes(dictionary)
    
    print("\n💡 PRÓXIMOS PASOS:")
    print("   1. Si hay PKL faltantes, extrae Keypoints.rar completamente")
    print("   2. Si el formato PKL es diferente, ajusta extract_hand_sequence()")
    print("   3. Re-ejecuta: python src/training/train_v4.py")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()