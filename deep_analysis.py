"""
Análise detalhada dos resultados do modelo de classificação de gêneros musicais
"""
import numpy as np
import json
from pathlib import Path
import yaml
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from collections import Counter

def load_data_and_predictions():
    """Carrega dados e recria predições para análise"""
    config_path = Path("config.yml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    wavelet_db4_hog_data_path = config["data"]["wavelet_db4_hog_data_path"]
    targets_path = config["data"]["targets_path"]
    models_path = Path("models")
    
    # Carregar dados
    x1 = np.load(f"{wavelet_db4_hog_data_path}/fold1/X_wavelet_db4_hog.npy")
    x2 = np.load(f"{wavelet_db4_hog_data_path}/fold2/X_wavelet_db4_hog.npy")
    x3 = np.load(f"{wavelet_db4_hog_data_path}/fold3/X_wavelet_db4_hog.npy")
    
    y1 = np.load(f"{targets_path}/fold1/y_targets.npy")
    y2 = np.load(f"{targets_path}/fold2/y_targets.npy")
    y3 = np.load(f"{targets_path}/fold3/y_targets.npy")
    
    X_all = np.vstack((x1, x2, x3))
    y_all_strings = np.hstack((y1, y2, y3))
    
    le = LabelEncoder()
    y_all_encoded = le.fit_transform(y_all_strings)
    
    # Carregar melhor modelo e fazer predições
    best_params_path = models_path / 'xgboost_best_params_wavelet_db4.json'
    with open(best_params_path, 'r') as f:
        best_data = json.load(f)
    best_params = best_data['best_params']
    
    # Adicionar parâmetros obrigatórios
    best_params['objective'] = 'multi:softmax'
    best_params['num_class'] = len(le.classes_)
    best_params['eval_metric'] = 'mlogloss'
    best_params['random_state'] = 42
    
    # Recriar predições usando cross-validation
    from sklearn.model_selection import PredefinedSplit
    test_fold_indices = [0] * len(y1) + [1] * len(y2) + [2] * len(y3)
    ps = PredefinedSplit(test_fold=np.array(test_fold_indices))
    
    all_preds_encoded = []
    all_true_encoded = []
    feature_importances = []
    
    print("Recriando predições para análise...")
    for fold_num, (train_idx, test_idx) in enumerate(ps.split(X_all, y_all_encoded), 1):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all_encoded[train_idx], y_all_encoded[test_idx]
        
        model = xgb.XGBClassifier(**best_params)
        model.fit(X_train, y_train, verbose=False)
        
        preds = model.predict(X_test)
        all_preds_encoded.extend(preds)
        all_true_encoded.extend(y_test)
        
        # Coletar importância das features
        feature_importances.append(model.feature_importances_)
    
    y_true_labels = le.inverse_transform(all_true_encoded)
    y_pred_labels = le.inverse_transform(all_preds_encoded)
    
    return (X_all, y_all_strings, y_true_labels, y_pred_labels, 
            le.classes_, feature_importances, best_params)

def analyze_confusion_patterns(y_true, y_pred, classes):
    """Analisa padrões de confusão entre classes"""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    print("\n" + "="*80)
    print("ANÁLISE DE PADRÕES DE CONFUSÃO")
    print("="*80)
    
    # Encontrar os maiores erros
    errors = []
    for i, true_class in enumerate(classes):
        for j, pred_class in enumerate(classes):
            if i != j and cm[i, j] > 0:
                errors.append({
                    'true': true_class,
                    'pred': pred_class,
                    'count': cm[i, j],
                    'percentage': cm[i, j] / cm[i].sum() * 100
                })
    
    errors.sort(key=lambda x: x['count'], reverse=True)
    
    print("\nTop 15 maiores confusões:")
    print(f"{'Verdadeiro':<15} {'Predito':<15} {'Quantidade':<12} {'% do Total':<12}")
    print("-" * 60)
    for error in errors[:15]:
        print(f"{error['true']:<15} {error['pred']:<15} {error['count']:<12} {error['percentage']:>10.1f}%")
    
    # Agrupar por classe verdadeira
    print("\n" + "-"*80)
    print("ANÁLISE POR CLASSE VERDADEIRA:")
    print("-"*80)
    
    for i, true_class in enumerate(classes):
        total = cm[i].sum()
        correct = cm[i, i]
        accuracy = correct / total * 100 if total > 0 else 0
        
        print(f"\n{true_class} (Acurácia: {accuracy:.1f}%):")
        print(f"  Total: {total}, Corretos: {correct}, Erros: {total - correct}")
        
        # Top 3 erros mais comuns
        errors_for_class = [(classes[j], cm[i, j]) for j in range(len(classes)) if i != j and cm[i, j] > 0]
        errors_for_class.sort(key=lambda x: x[1], reverse=True)
        
        if errors_for_class:
            print("  Principais confusões:")
            for pred_class, count in errors_for_class[:3]:
                print(f"    -> {pred_class}: {count} vezes ({count/total*100:.1f}%)")
    
    return cm, errors

def analyze_feature_importance(feature_importances, num_features=50):
    """Analisa importância das features"""
    print("\n" + "="*80)
    print("ANÁLISE DE IMPORTÂNCIA DAS FEATURES")
    print("="*80)
    
    # Média da importância entre folds
    avg_importance = np.mean(feature_importances, axis=0)
    
    # Top features
    top_indices = np.argsort(avg_importance)[-num_features:][::-1]
    
    print(f"\nTop {num_features} features mais importantes:")
    print(f"{'Rank':<6} {'Índice':<10} {'Importância':<15} {'% do Total':<12}")
    print("-" * 50)
    
    total_importance = avg_importance.sum()
    for rank, idx in enumerate(top_indices, 1):
        importance = avg_importance[idx]
        percentage = importance / total_importance * 100
        print(f"{rank:<6} {idx:<10} {importance:<15.6f} {percentage:>10.2f}%")
    
    # Estatísticas
    print(f"\nEstatísticas de importância:")
    print(f"  Média: {avg_importance.mean():.6f}")
    print(f"  Mediana: {np.median(avg_importance):.6f}")
    print(f"  Desvio padrão: {avg_importance.std():.6f}")
    print(f"  Features com importância > 0.001: {(avg_importance > 0.001).sum()}")
    print(f"  Features com importância > 0.0001: {(avg_importance > 0.0001).sum()}")
    
    return avg_importance

def compare_feature_types():
    """Compara diferentes tipos de features disponíveis"""
    print("\n" + "="*80)
    print("COMPARAÇÃO DE TIPOS DE FEATURES")
    print("="*80)
    
    config_path = Path("config.yml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    feature_types = {
        'HOG': config["data"]["hog_data_path"],
        'Wavelet DB4 + HOG': config["data"]["wavelet_db4_hog_data_path"],
        'Wavelet Haar + HOG': config["data"]["wavelet_haar_hog_data_path"]
    }
    
    print("\nDimensões das features:")
    for name, path in feature_types.items():
        try:
            x1 = np.load(f"{path}/fold1/X_{path.split('/')[-2] if 'wavelet' in path else 'hog'}.npy")
            print(f"  {name:25s}: {x1.shape[1]:>6d} features")
        except Exception as e:
            print(f"  {name:25s}: Não disponível ({str(e)[:50]})")

def generate_recommendations(y_true, y_pred, classes, cm, errors, feature_importance):
    """Gera recomendações baseadas na análise"""
    print("\n" + "="*80)
    print("PLANO DE AÇÃO E RECOMENDAÇÕES")
    print("="*80)
    
    # Calcular métricas por classe
    class_metrics = {}
    for i, cls in enumerate(classes):
        total = cm[i].sum()
        correct = cm[i, i]
        class_metrics[cls] = {
            'accuracy': correct / total if total > 0 else 0,
            'total': total,
            'errors': total - correct
        }
    
    # Identificar classes problemáticas
    problem_classes = [cls for cls, metrics in class_metrics.items() 
                      if metrics['accuracy'] < 0.4]
    
    # Identificar pares de classes mais confundidos
    top_confusions = errors[:10]
    
    recommendations = []
    
    # 1. Análise de features
    recommendations.append({
        'categoria': 'Features',
        'prioridade': 'ALTA',
        'problema': f'Features HOG podem não ser suficientemente discriminativas. {len(feature_importance[feature_importance > 0.001])} features têm importância significativa de {len(feature_importance)} totais.',
        'acoes': [
            'Testar diferentes configurações de HOG (orientations, pixels_per_cell)',
            'Adicionar features de MFCC ou outras características espectrais',
            'Testar features de wavelet Haar para comparação',
            'Considerar redução de dimensionalidade (PCA) ou seleção de features',
            'Adicionar features estatísticas dos coeficientes wavelet (média, std, skewness)'
        ]
    })
    
    # 2. Classes problemáticas
    if problem_classes:
        recommendations.append({
            'categoria': 'Classes Problemáticas',
            'prioridade': 'ALTA',
            'problema': f'Classes com acurácia < 40%: {", ".join(problem_classes)}',
            'acoes': [
                'Investigar similaridade acústica entre essas classes',
                'Considerar agrupamento de classes similares (ex: forro, sertaneja, pagode)',
                'Aumentar amostras dessas classes se possível',
                'Usar técnicas de data augmentation específicas',
                'Aplicar classificação hierárquica (primeiro identificar grupo, depois classe)'
            ]
        })
    
    # 3. Confusões específicas
    if top_confusions:
        confused_pairs = [(e['true'], e['pred']) for e in top_confusions[:5]]
        recommendations.append({
            'categoria': 'Confusões Específicas',
            'prioridade': 'MÉDIA',
            'problema': f'Maiores confusões: {", ".join([f"{t}→{p}" for t, p in confused_pairs])}',
            'acoes': [
                'Criar features específicas para distinguir esses pares',
                'Usar ensemble com modelos especializados por par de classes',
                'Aplicar análise de características espectrais específicas desses gêneros'
            ]
        })
    
    # 4. Modelo
    recommendations.append({
        'categoria': 'Modelo',
        'prioridade': 'MÉDIA',
        'problema': 'XGBoost pode não estar explorando o espaço de hiperparâmetros adequadamente',
        'acoes': [
            'Aumentar número de trials no Optuna (atualmente 15)',
            'Testar outros algoritmos: Random Forest, SVM, Neural Networks',
            'Implementar ensemble de múltiplos modelos',
            'Usar classificação multi-label ou hierárquica',
            'Aplicar técnicas de boosting mais avançadas (LightGBM, CatBoost)'
        ]
    })
    
    # 5. Dados
    recommendations.append({
        'categoria': 'Dados',
        'prioridade': 'BAIXA',
        'problema': 'Dataset pequeno (30 amostras por classe por fold)',
        'acoes': [
            'Aplicar data augmentation (rotação, espelhamento, ruído)',
            'Usar técnicas de transfer learning',
            'Coletar mais dados se possível',
            'Usar validação cruzada estratificada mais robusta'
        ]
    })
    
    # Imprimir recomendações
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['categoria']} [{rec['prioridade']}]")
        print(f"   Problema: {rec['problema']}")
        print(f"   Ações:")
        for action in rec['acoes']:
            print(f"     • {action}")
    
    return recommendations

def create_confusion_matrix_plot(cm, classes, output_path='matriz_confusao_detalhada.png'):
    """Cria visualização detalhada da matriz de confusão"""
    plt.figure(figsize=(14, 12))
    
    # Normalizar por linha (percentual de cada classe verdadeira)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Criar subplots
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Matriz absoluta
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes,
                cmap='Blues', ax=axes[0], cbar_kws={'label': 'Quantidade'})
    axes[0].set_title('Matriz de Confusão (Valores Absolutos)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Rótulo Verdadeiro', fontsize=12)
    axes[0].set_xlabel('Rótulo Predito', fontsize=12)
    
    # Matriz normalizada
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', xticklabels=classes, yticklabels=classes,
                cmap='Blues', ax=axes[1], cbar_kws={'label': 'Percentual'})
    axes[1].set_title('Matriz de Confusão (Percentual por Linha)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Rótulo Verdadeiro', fontsize=12)
    axes[1].set_xlabel('Rótulo Predito', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nMatriz de confusão detalhada salva em: {output_path}")

def main():
    print("="*80)
    print("ANÁLISE DETALHADA DO MODELO DE CLASSIFICAÇÃO DE GÊNEROS MUSICAIS")
    print("="*80)
    
    # Carregar dados e predições
    X_all, y_all_strings, y_true, y_pred, classes, feature_importances, best_params = load_data_and_predictions()
    
    # Análise de confusão
    cm, errors = analyze_confusion_patterns(y_true, y_pred, classes)
    
    # Análise de importância de features
    avg_importance = analyze_feature_importance(feature_importances)
    
    # Comparar tipos de features
    compare_feature_types()
    
    # Gerar recomendações
    recommendations = generate_recommendations(y_true, y_pred, classes, cm, errors, avg_importance)
    
    # Criar visualizações
    create_confusion_matrix_plot(cm, classes)
    
    # Salvar análise completa
    analysis_output = {
        'confusion_matrix': cm.tolist(),
        'errors': errors,
        'feature_importance_stats': {
            'mean': float(avg_importance.mean()),
            'median': float(np.median(avg_importance)),
            'std': float(avg_importance.std()),
            'features_above_threshold': int((avg_importance > 0.001).sum())
        },
        'recommendations': recommendations,
        'best_params': best_params
    }
    
    output_path = Path('models/analysis_report.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_output, f, ensure_ascii=False, indent=2)
    
    print(f"\n\nAnálise completa salva em: {output_path}")
    print("\n" + "="*80)
    print("ANÁLISE CONCLUÍDA")
    print("="*80)

if __name__ == "__main__":
    main()


