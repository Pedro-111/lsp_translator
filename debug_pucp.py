import json
import pickle
from collections import Counter
from pathlib import Path

def analyze_pucp_dataset():
    """Análisis completo del dataset PUCP"""
    
    dict_path = Path("lsp_dataset/dict.json")
    keypoints_dir = Path("lsp_dataset/Keypoints/Keypoints/pkl")
    
    with open(dict_path, 'r', encoding='utf-8') as f:
        dictionary = json.load(f)
    
    print("🔍 ANÁLISIS COMPLETO DATASET PUCP")
    print("="*60)
    
    total_instances = 0
    instances_per_class = []
    
    for gloss_id, gloss_data in dictionary.items():
        gloss_name = gloss_data['gloss']
        instances = gloss_data['instances']
        instances_per_class.append((gloss_name, len(instances)))
        total_instances += len(instances)
    
    # Estadísticas
    instances_per_class.sort(key=lambda x: x[1], reverse=True)
    
    print(f"📊 ESTADÍSTICAS GENERALES:")
    print(f"   • Total clases: {len(dictionary)}")
    print(f"   • Total instancias: {total_instances}")
    print(f"   • Promedio instancias/clase: {total_instances/len(dictionary):.1f}")
    
    print(f"\n📈 DISTRIBUCIÓN:")
    distribution = Counter([count for _, count in instances_per_class])
    for count, num_classes in sorted(distribution.items()):
        print(f"   • {num_classes} clases con {count} instancias")
    
    print(f"\n🏆 TOP 20 CLASES MÁS POPULARES:")
    for i, (gloss, count) in enumerate(instances_per_class[:20]):
        print(f"   {i+1:2d}. {gloss}: {count} instancias")
    
    print(f"\n📉 20 CLASES MENOS POPULARES:")
    for i, (gloss, count) in enumerate(instances_per_class[-20:]):
        print(f"   {i+1:2d}. {gloss}: {count} instancias")
    
    # Recomendación
    print(f"\n💡 RECOMENDACIONES DE ENTRENAMIENTO:")
    for min_samples in [20, 15, 10, 8, 5]:
        valid_classes = sum(1 for _, count in instances_per_class if count >= min_samples)
        total_sequences = sum(count for _, count in instances_per_class if count >= min_samples)
        if valid_classes > 0:
            print(f"   • Con mínimo {min_samples} muestras: {valid_classes} clases, {total_sequences} secuencias")

if __name__ == "__main__":
    analyze_pucp_dataset()