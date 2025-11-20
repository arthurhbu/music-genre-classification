"""
Script para treinar modelo XGBoost com features Wavelet Haar + HOG
Baseado em train_model_xgboost.py, mas usando Haar em vez de DB4
"""
import numpy as np
import os
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
import xgboost as xgb
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import time
import json
import os
    
def train_model_xgboost_haar():
    
    config_path = Path(__file__).resolve().parents[2] / "config.yml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    wavelet_haar_hog_data_path = config["data"]["wavelet_haar_hog_data_path"]
    targets_path = config["data"]["targets_path"]
    
    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    
    x1 = np.load(os.path.join(wavelet_haar_hog_data_path, "fold1", "X_wavelet_haar_hog.npy"))
    x2 = np.load(os.path.join(wavelet_haar_hog_data_path, "fold2", "X_wavelet_haar_hog.npy"))
    x3 = np.load(os.path.join(wavelet_haar_hog_data_path, "fold3", "X_wavelet_haar_hog.npy"))
    
    y1 = np.load(os.path.join(targets_path, "fold1", "y_targets.npy"))
    y2 = np.load(os.path.join(targets_path, "fold2", "y_targets.npy"))
    y3 = np.load(os.path.join(targets_path, "fold3", "y_targets.npy"))
    
    X_all = np.vstack((x1, x2, x3))
    y_all_strings = np.hstack((y1, y2, y3))
    
    le = LabelEncoder()
    y_all_encoded = le.fit_transform(y_all_strings)
    num_classes = len(le.classes_)
    
    test_fold_indices = [0] * len(y1) + [1] * len(y2) + [2] * len(y3)
    ps = PredefinedSplit(test_fold=np.array(test_fold_indices))

    def objective(trial):
        trial_start = time.time()
        print(f"\n[Trial {trial.number}] Iniciando...")
        
        params = {
            'objective': 'multi:softmax',
            'num_class': num_classes,
            'eval_metric': 'mlogloss',
            'n_jobs': 1,
            'random_state': 42,
            'n_estimators': trial.suggest_int('n_estimators', 50, 200, step=50),
            'learning_rate': trial.suggest_float('learning_rate', 0.05, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 6), 
            'subsample': trial.suggest_float('subsample', 0.7, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),  
            'gamma': trial.suggest_float('gamma', 0, 3),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        }

        scores = []
        for fold_num, (train_idx, val_idx) in enumerate(ps.split(X_all, y_all_encoded), 1):
            fold_start = time.time()
            print(f"  [Trial {trial.number}] Fold {fold_num}/3...", end=' ', flush=True)
            
            X_train_fold, X_val_fold = X_all[train_idx], X_all[val_idx]
            y_train_fold, y_val_fold = y_all_encoded[train_idx], y_all_encoded[val_idx]
            
            try:
                model = xgb.XGBClassifier(**params, early_stopping_rounds=10)  
                model.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    verbose=False
                )
            except TypeError:
                model = xgb.XGBClassifier(**params, early_stopping_rounds=10)  
                model.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    verbose=False
                )
            
            preds = model.predict(X_val_fold)
            acc = accuracy_score(y_val_fold, preds)
            scores.append(acc)
            
            fold_time = time.time() - fold_start
            print(f"acc={acc:.4f} ({fold_time:.1f}s)")
        
        accuracy_media = np.mean(scores)
        trial_time = time.time() - trial_start
        
        # Reportar para pruning ANTES de verificar
        trial.report(accuracy_media, step=0)
        
        # Verificar pruning
        if trial.should_prune():
            print(f"  [Trial {trial.number}] PRUNED (muito ruim) - {trial_time:.1f}s")
            raise optuna.TrialPruned()
        
        print(f"  [Trial {trial.number}] Concluído: acurácia média = {accuracy_media:.4f} ({trial_time:.1f}s)")
        
        return accuracy_media
    
    storage_path = models_path / "optuna_xgb_study_haar.db"
    study = optuna.create_study(
        study_name="xgb_wavelet_haar",
        storage=f"sqlite:///{storage_path}",
        load_if_exists=True,
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3,   
            n_warmup_steps=0,
            interval_steps=1
        )
    )

    
    # Número de trials configurável (env > config > default)
    n_trials = int(os.environ.get("N_TRIALS", 0)) or \
               int(os.environ.get("XGB_N_TRIALS", 0)) or \
               int(yaml.safe_load(open(config_path)).get("train", {}).get("n_trials", 15))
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
    # Salvar melhores hiperparâmetros e melhor valor
    best_params_path = models_path / 'xgboost_best_params_wavelet_haar.json'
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
    
    print("\nTreinando modelo final com early stopping...")
    modelos_por_fold = []
    for fold_num, (train_idx, test_idx) in enumerate(ps.split(X_all, y_all_encoded), 1):
        X_train, X_test = X_all[train_idx], X_all[test_idx]
        
        y_train, y_test = y_all_encoded[train_idx], y_all_encoded[test_idx]
        
        try:
            best_model = xgb.XGBClassifier(**best_params, early_stopping_rounds=20)
            best_model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False
            )
        except TypeError:
            best_model = xgb.XGBClassifier(**best_params)
            best_model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                early_stopping_rounds=20,
                verbose=False
            )
        
        preds = best_model.predict(X_test)
        caminho_modelo_fold = models_path / f'xgboost_model_wavelet_haar_fold{fold_num}.json'
        best_model.save_model(caminho_modelo_fold)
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
    plt.title(f'Matriz de Confusão XGBoost Haar (Agregada dos 3 Folds)\nAcurácia: {acc_total:.4f}')
    plt.ylabel('Rótulo Verdadeiro')
    plt.xlabel('Rótulo Predito')
    plt.tight_layout()
    plt.savefig('matriz_confusao_xgboost_haar.png')
    print("\nMatriz de confusão salva como 'matriz_confusao_xgboost_haar.png'")
    
    final_model = xgb.XGBClassifier(**best_params, random_state=42)
    final_model.fit(X_all, y_all_encoded)
    final_model_path = models_path / 'xgboost_model_wavelet_haar_final.json'
    final_model.save_model(final_model_path)
    np.save(models_path / 'label_encoder_classes_haar.npy', le.classes_)
    # Salvar resumo de métricas
    metrics_summary_path = models_path / 'metrics_xgboost_wavelet_haar.json'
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
    print(f"Classes do LabelEncoder salvas em {models_path / 'label_encoder_classes_haar.npy'}")
    print(f"Métricas salvas em {metrics_summary_path}")

    return study.best_value, study.best_params
    
        
def main():
    train_model_xgboost_haar()

if __name__ == "__main__":
    main()


