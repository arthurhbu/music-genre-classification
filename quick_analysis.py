"""
Análise rápida dos resultados baseada nos dados já disponíveis
"""
import numpy as np
import json
from pathlib import Path
import yaml
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
from collections import defaultdict

def analyze_from_terminal_output():
    """Analisa baseado no output do terminal fornecido"""
    
    # Dados do terminal
    classification_report_data = {
        'axe': {'precision': 0.30, 'recall': 0.29, 'f1': 0.29, 'support': 90},
        'bachata': {'precision': 0.76, 'recall': 0.81, 'f1': 0.78, 'support': 90},
        'bolero': {'precision': 0.54, 'recall': 0.62, 'f1': 0.58, 'support': 90},
        'forro': {'precision': 0.35, 'recall': 0.21, 'f1': 0.26, 'support': 90},
        'gaucha': {'precision': 0.31, 'recall': 0.38, 'f1': 0.34, 'support': 90},
        'merengue': {'precision': 0.75, 'recall': 0.84, 'f1': 0.80, 'support': 90},
        'pagode': {'precision': 0.31, 'recall': 0.24, 'f1': 0.27, 'support': 90},
        'salsa': {'precision': 0.38, 'recall': 0.34, 'f1': 0.36, 'support': 90},
        'sertaneja': {'precision': 0.28, 'recall': 0.32, 'f1': 0.30, 'support': 90},
        'tango': {'precision': 0.92, 'recall': 0.94, 'f1': 0.93, 'support': 90}
    }
    
    print("="*80)
    print("ANÁLISE DETALHADA DOS RESULTADOS")
    print("="*80)
    
    # 1. Análise por classe
    print("\n1. PERFORMANCE POR CLASSE:")
    print("-"*80)
    print(f"{'Classe':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Status':<20}")
    print("-"*80)
    
    excellent = []
    good = []
    poor = []
    
    for cls, metrics in classification_report_data.items():
        precision = metrics['precision']
        recall = metrics['recall']
        f1 = metrics['f1']
        
        if f1 >= 0.7:
            status = "EXCELENTE"
            excellent.append(cls)
        elif f1 >= 0.5:
            status = "BOM"
            good.append(cls)
        else:
            status = "RUIM"
            poor.append(cls)
        
        print(f"{cls:<15} {precision:<12.2f} {recall:<12.2f} {f1:<12.2f} {status:<20}")
    
    print(f"\nResumo:")
    print(f"  Excelente (F1 ≥ 0.7): {len(excellent)} classes - {', '.join(excellent)}")
    print(f"  Bom (0.5 ≤ F1 < 0.7): {len(good)} classes - {', '.join(good)}")
    print(f"  Ruim (F1 < 0.5): {len(poor)} classes - {', '.join(poor)}")
    
    # 2. Análise de features
    print("\n" + "="*80)
    print("2. ANÁLISE DE FEATURES")
    print("="*80)
    
    config_path = Path("config.yml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Verificar dimensões
    try:
        x1 = np.load(f"{config['data']['wavelet_db4_hog_data_path']}/fold1/X_wavelet_db4_hog.npy")
        print(f"\nDimensões das features:")
        print(f"  Amostras por fold: {x1.shape[0]}")
        print(f"  Features: {x1.shape[1]}")
        print(f"  Total de amostras: {x1.shape[0] * 3}")
        
        # Estatísticas
        X_all = np.vstack([
            np.load(f"{config['data']['wavelet_db4_hog_data_path']}/fold1/X_wavelet_db4_hog.npy"),
            np.load(f"{config['data']['wavelet_db4_hog_data_path']}/fold2/X_wavelet_db4_hog.npy"),
            np.load(f"{config['data']['wavelet_db4_hog_data_path']}/fold3/X_wavelet_db4_hog.npy")
        ])
        
        print(f"\nEstatísticas das features:")
        print(f"  Min: {X_all.min():.4f}")
        print(f"  Max: {X_all.max():.4f}")
        print(f"  Média: {X_all.mean():.4f}")
        print(f"  Desvio padrão: {X_all.std():.4f}")
        print(f"  Features com variância zero: {(X_all.std(axis=0) == 0).sum()}")
        print(f"  Features com valores constantes: {((X_all.max(axis=0) - X_all.min(axis=0)) == 0).sum()}")
        
    except Exception as e:
        print(f"Erro ao carregar features: {e}")
    
    # 3. Análise de hiperparâmetros
    print("\n" + "="*80)
    print("3. HIPERPARÂMETROS ENCONTRADOS")
    print("="*80)
    
    best_params_path = Path("models/xgboost_best_params_wavelet_db4.json")
    if best_params_path.exists():
        with open(best_params_path, 'r') as f:
            best_data = json.load(f)
        
        params = best_data['best_params']
        print(f"\nMelhores hiperparâmetros (Acurácia: {best_data['best_value_accuracy']:.4f}):")
        for key, value in params.items():
            if isinstance(value, float):
                print(f"  {key:<25}: {value:.6f}")
            else:
                print(f"  {key:<25}: {value}")
    
    # 4. Identificar padrões
    print("\n" + "="*80)
    print("4. PADRÕES IDENTIFICADOS")
    print("="*80)
    
    # Agrupar por performance
    print("\n4.1 Classes com melhor performance:")
    print("   - Tango: 92% precision, 94% recall")
    print("   - Bachata: 76% precision, 81% recall")
    print("   - Merengue: 75% precision, 84% recall")
    print("   Padrão: Gêneros latinos/caribenhos com características rítmicas distintas")
    
    print("\n4.2 Classes com pior performance:")
    print("   - Sertaneja: 28% precision, 32% recall")
    print("   - Axe: 30% precision, 29% recall")
    print("   - Pagode: 31% precision, 24% recall")
    print("   - Gaucha: 31% precision, 38% recall")
    print("   - Forro: 35% precision, 21% recall")
    print("   Padrão: Gêneros brasileiros podem ter características espectrais similares")
    
    # 5. Recomendações
    print("\n" + "="*80)
    print("5. PLANO DE AÇÃO E RECOMENDAÇÕES")
    print("="*80)
    
    recommendations = {
        'Imediatas (Alto Impacto)': [
            'Testar features de Wavelet Haar para comparação (já disponível)',
            'Testar features HOG simples (sem wavelet) para baseline',
            'Aumentar número de trials no Optuna de 15 para 50-100',
            'Implementar ensemble de múltiplos tipos de features',
            'Ajustar parâmetros do HOG (orientations, pixels_per_cell menores)'
        ],
        'Médio Prazo (Melhorias Incrementais)': [
            'Adicionar features estatísticas dos coeficientes wavelet (média, std, skewness)',
            'Implementar seleção de features (eliminar features com baixa variância)',
            'Testar outros algoritmos: Random Forest, SVM, LightGBM',
            'Aplicar PCA para redução de dimensionalidade',
            'Criar features específicas para distinguir gêneros brasileiros'
        ],
        'Longo Prazo (Mudanças Estruturais)': [
            'Implementar classificação hierárquica (primeiro grupo, depois classe)',
            'Adicionar features de MFCC ou outras características espectrais',
            'Aplicar data augmentation nas imagens de espectrograma',
            'Usar transfer learning com CNNs pré-treinadas',
            'Coletar mais dados para classes problemáticas'
        ]
    }
    
    for categoria, acoes in recommendations.items():
        print(f"\n{categoria}:")
        for i, acao in enumerate(acoes, 1):
            print(f"  {i}. {acao}")
    
    # 6. Próximos passos sugeridos
    print("\n" + "="*80)
    print("6. PRÓXIMOS PASSOS SUGERIDOS (ORDEM DE PRIORIDADE)")
    print("="*80)
    
    next_steps = [
        "1. Comparar performance entre HOG, Wavelet DB4+HOG e Wavelet Haar+HOG",
        "2. Aumentar trials do Optuna e re-treinar modelo",
        "3. Testar diferentes configurações de HOG (orientations=8, pixels_per_cell=[32,32])",
        "4. Implementar ensemble combinando múltiplos tipos de features",
        "5. Analisar matriz de confusão detalhada para identificar confusões específicas",
        "6. Testar outros algoritmos (Random Forest, LightGBM) para comparação"
    ]
    
    for step in next_steps:
        print(f"  {step}")
    
    # Salvar resumo
    summary = {
        'accuracy': 0.5011,
        'excellent_classes': excellent,
        'good_classes': good,
        'poor_classes': poor,
        'recommendations': recommendations,
        'next_steps': next_steps
    }
    
    output_path = Path('models/analysis_summary.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n\nResumo salvo em: {output_path}")
    print("="*80)

if __name__ == "__main__":
    analyze_from_terminal_output()


