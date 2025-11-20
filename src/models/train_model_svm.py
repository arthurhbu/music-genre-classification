"""
Script para treinar modelo SVM com features Wavelet DB4 + HOG
SVM pode funcionar melhor que XGBoost para este tipo de problema
"""
import numpy as np
import os
from pathlib import Path
import yaml
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import time
import json
from joblib import dump, load

def train_model_svm(wavelet_type='db4'):
    """
    Treina modelo SVM com features wavelet
    
    Args:
        wavelet_type: 'db4' ou 'haar'
    """
    
    config_path = Path(__file__).resolve().parents[2] / "config.yml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    if wavelet_type == 'db4':
        wavelet_data_path = config["data"]["wavelet_db4_hog_data_path"]
        model_prefix = "svm_wavelet_db4"
    elif wavelet_type == 'haar':
        wavelet_data_path = config["data"]["wavelet_haar_hog_data_path"]
        model_prefix = "svm_wavelet_haar"
    else:
        raise ValueError("wavelet_type deve ser 'db4' ou 'haar'")
    
    targets_path = config["data"]["targets_path"]
    
    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    
    x1 = np.load(os.path.join(wavelet_data_path, "fold1", f"X_wavelet_{wavelet_type}_hog.npy"))
    x2 = np.load(os.path.join(wavelet_data_path, "fold2", f"X_wavelet_{wavelet_type}_hog.npy"))
    x3 = np.load(os.path.join(wavelet_data_path, "fold3", f"X_wavelet_{wavelet_type}_hog.npy"))
    
    y1 = np.load(os.path.join(targets_path, "fold1", "y_targets.npy"))
    y2 = np.load(os.path.join(targets_path, "fold2", "y_targets.npy"))
    y3 = np.load(os.path.join(targets_path, "fold3", "y_targets.npy"))
    
    X_all = np.vstack((x1, x2, x3))
    y_all_strings = np.hstack((y1, y2, y3))
    
    le = LabelEncoder()
    y_all_encoded = le.fit_transform(y_all_strings)
    num_classes = len(le.classes_)
    
    # Normalizar features (importante para SVM)
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)
    
    test_fold_indices = [0] * len(y1) + [1] * len(y2) + [2] * len(y3)
    ps = PredefinedSplit(test_fold=np.array(test_fold_indices))

    def objective(trial):
        trial_start = time.time()
        print(f"\n[Trial {trial.number}] Iniciando...")
        
        # Hiperparâmetros para SVM
        C = trial.suggest_float('C', 0.1, 100, log=True)
        gamma = trial.suggest_categorical('gamma', ['scale', 'auto']) or \
                trial.suggest_float('gamma', 1e-5, 1e-1, log=True)
        kernel = trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid'])
        
        # Parâmetros adicionais para kernel poly
        degree = 3
        if kernel == 'poly':
            degree = trial.suggest_int('degree', 2, 5)
        
        params = {
            'C': C,
            'gamma': gamma,
            'kernel': kernel,
            'degree': degree if kernel == 'poly' else 3,
            'random_state': 42,
            'max_iter': 1000,  # Limitar iterações para não demorar muito
        }

        scores = []
        for fold_num, (train_idx, val_idx) in enumerate(ps.split(X_all_scaled, y_all_encoded), 1):
            fold_start = time.time()
            print(f"  [Trial {trial.number}] Fold {fold_num}/3...", end=' ', flush=True)
            
            X_train_fold, X_val_fold = X_all_scaled[train_idx], X_all_scaled[val_idx]
            y_train_fold, y_val_fold = y_all_encoded[train_idx], y_all_encoded[val_idx]
            
            try:
                model = SVC(**params)
                model.fit(X_train_fold, y_train_fold)
            except Exception as e:
                print(f"Erro no treinamento: {e}")
                return 0.0
            
            preds = model.predict(X_val_fold)
            acc = accuracy_score(y_val_fold, preds)
            scores.append(acc)
            
            fold_time = time.time() - fold_start
            print(f"acc={acc:.4f} ({fold_time:.1f}s)")
        
        accuracy_media = np.mean(scores)
        trial_time = time.time() - trial_start
        
        # Reportar para pruning
        trial.report(accuracy_media, step=0)
        
        # Verificar pruning
        if trial.should_prune():
            print(f"  [Trial {trial.number}] PRUNED (muito ruim) - {trial_time:.1f}s")
            raise optuna.TrialPruned()
        
        print(f"  [Trial {trial.number}] Concluído: acurácia média = {accuracy_media:.4f} ({trial_time:.1f}s)")
        
        return accuracy_media
    
    storage_path = models_path / f"optuna_svm_study_{wavelet_type}.db"
    study = optuna.create_study(
        study_name=f"svm_wavelet_{wavelet_type}",
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3,   
            n_warmup_steps=0,
            interval_steps=1
        )
    )

    
    # Número de trials configurável
    n_trials = int(os.environ.get("N_TRIALS", 0)) or \
               int(os.environ.get("SVM_N_TRIALS", 0)) or \
               int(yaml.safe_load(open(config_path)).get("train", {}).get("n_trials", 20))
    print(f"Total de trials: {n_trials}")
    print("Pressione Ctrl+C para parar a qualquer momento\n")
    
    try:
        study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário. Prosseguindo com o melhor resultado disponível...")
    
    print("Melhores hiperparâmetros:")
    print(study.best_params)
    print("Melhor acurácia:")
    print(study.best_value)
    
    best_params = study.best_params.copy()
    # Salvar melhores hiperparâmetros
    best_params_path = models_path / f'{model_prefix}_best_params.json'
    with open(best_params_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                "best_params": best_params,
                "best_value_accuracy": float(study.best_value)
            },
            f,
            ensure_ascii=False,
            indent=2
        )
    print(f"Melhores hiperparâmetros salvos em: {best_params_path}")
    
    all_preds_encoded = []
    all_true_encoded = []
    fold_metrics = []
    
    print("\nTreinando modelo final...")
    modelos_por_fold = []
    for fold_num, (train_idx, test_idx) in enumerate(ps.split(X_all_scaled, y_all_encoded), 1):
        X_train, X_test = X_all_scaled[train_idx], X_all_scaled[test_idx]
        y_train, y_test = y_all_encoded[train_idx], y_all_encoded[test_idx]
        
        best_model = SVC(**best_params)
        best_model.fit(X_train, y_train)
        
        preds = best_model.predict(X_test)
        caminho_modelo_fold = models_path / f'{model_prefix}_fold{fold_num}.joblib'
        dump(best_model, caminho_modelo_fold)
        modelos_por_fold.append(caminho_modelo_fold)
        
        all_preds_encoded.extend(preds)
        all_true_encoded.extend(y_test)
        
        accuracy = accuracy_score(y_test, preds)
        print(f"Fold {fold_num} - Acurácia: {accuracy:.4f}")
        fold_metrics.append({"fold": fold_num, "accuracy": float(accuracy)})
        
    y_true_labels = le.inverse_transform(all_true_encoded)
    y_pred_labels = le.inverse_transform(all_preds_encoded)
    
    print(classification_report(y_true_labels, y_pred_labels, target_names=le.classes_))
    
    acc_total = accuracy_score(y_true_labels, y_pred_labels)
    print(f"Acurácia Agregada (Verificação): {acc_total:.4f}")

    cm = confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues')
    plt.title(f'Matriz de Confusão SVM {wavelet_type.upper()} (Agregada dos 3 Folds)\nAcurácia: {acc_total:.4f}')
    plt.ylabel('Rótulo Verdadeiro')
    plt.xlabel('Rótulo Predito')
    plt.tight_layout()
    plt.savefig(f'matriz_confusao_svm_{wavelet_type}.png')
    print(f"\nMatriz de confusão salva como 'matriz_confusao_svm_{wavelet_type}.png'")
    
    # Treinar modelo final com todos os dados
    final_model = SVC(**best_params)
    final_model.fit(X_all_scaled, y_all_encoded)
    final_model_path = models_path / f'{model_prefix}_final.joblib'
    dump(final_model, final_model_path)
    
    # Salvar scaler e label encoder
    dump(scaler, models_path / f'scaler_{model_prefix}.joblib')
    np.save(models_path / f'label_encoder_classes_{model_prefix}.npy', le.classes_)
    
    # Salvar resumo de métricas
    metrics_summary_path = models_path / f'metrics_{model_prefix}.json'
    with open(metrics_summary_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                "aggregate_accuracy": float(acc_total),
                "per_fold": fold_metrics,
                "label_classes": le.classes_.tolist()
            },
            f,
            ensure_ascii=False,
            indent=2
        )
    
    print("\nModelos salvos:")
    for caminho in modelos_por_fold:
        print(f"  - {caminho}")
    print(f"  - {final_model_path}")
    print(f"Scaler salvo em {models_path / f'scaler_{model_prefix}.joblib'}")
    print(f"Classes do LabelEncoder salvas em {models_path / f'label_encoder_classes_{model_prefix}.npy'}")
    print(f"Métricas salvas em {metrics_summary_path}")

    return study.best_value, study.best_params
    
        
def main():
    import sys
    
    # Permitir escolher wavelet type via argumento
    wavelet_type = sys.argv[1] if len(sys.argv) > 1 else 'db4'
    
    if wavelet_type not in ['db4', 'haar']:
        print("Uso: python train_model_svm.py [db4|haar]")
        sys.exit(1)
    
    print(f"Treinando SVM com features Wavelet {wavelet_type.upper()}...")
    train_model_svm(wavelet_type=wavelet_type)

if __name__ == "__main__":
    main()


