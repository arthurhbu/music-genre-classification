"""
Script para treinar modelo SVM com features HOG (sem wavelets)
Baseado no treinamento do XGBoost, mas adaptado para SVM
"""
import numpy as np
import os
import sys
import signal
import traceback
from pathlib import Path
import yaml
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC, LinearSVC
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import time
import json
from joblib import dump, load
import warnings
warnings.filterwarnings('ignore')

def signal_handler(signum, frame):
    """Captura sinais do sistema operacional que podem matar o processo"""
    print(f"\n\n{'='*60}", flush=True)
    print(f"PROCESSO INTERROMPIDO POR SINAL DO SISTEMA: {signum}", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"Sinal recebido: {signum}", flush=True)
    print("\nPossíveis causas:", flush=True)
    print("1. Sistema operacional matou o processo (falta de memória)", flush=True)
    print("2. Memória insuficiente (OOM killer)", flush=True)
    print("3. Timeout do sistema", flush=True)
    print("4. Interrupção manual", flush=True)
    traceback.print_stack(frame)
    sys.exit(1)

# Registrar handler para SIGTERM (sinal de terminação)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, signal_handler)

def get_hog_suffix(hog_config: dict) -> str:
    """
    Gera um sufixo baseado nos parâmetros HOG para diferenciar experimentos.
    Exemplo: pixels_per_cell=[64, 64] -> "_64x64"
    """
    pixels_per_cell = hog_config.get("pixels_per_cell", [128, 128])
    if isinstance(pixels_per_cell, list) and len(pixels_per_cell) >= 2:
        return f"_{pixels_per_cell[0]}x{pixels_per_cell[1]}"
    return "_default"

def train_model_svm_hog():
    """
    Treina modelo SVM com features HOG (sem wavelets)
    """
    
    config_path = Path(__file__).resolve().parents[2] / "config.yml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    hog_config = config.get("hog_config", {})
    hog_suffix = get_hog_suffix(hog_config)
    
    # Adicionar sufixo ao caminho HOG para diferenciar experimentos
    base_hog_path = config["data"]["hog_data_path"]
    if base_hog_path.endswith("/"):
        base_hog_path = base_hog_path[:-1]
    hog_data_path = f"{base_hog_path}{hog_suffix}"
    targets_path = config["data"]["targets_path"]
    
    # Verificar se o caminho com sufixo existe, senão tentar sem sufixo (compatibilidade retroativa)
    test_path = Path(__file__).resolve().parents[2] / hog_data_path / "fold1"
    if not test_path.exists():
        # Tentar sem sufixo para dados antigos
        old_hog_data_path = config["data"]["hog_data_path"]
        old_test_path = Path(__file__).resolve().parents[2] / old_hog_data_path / "fold1"
        if old_test_path.exists():
            print(f"\n⚠️  AVISO: Usando dados antigos sem sufixo em '{old_hog_data_path}'")
            print(f"   Para usar o novo sistema de sufixos, regenere as features com build_features.py\n")
            hog_data_path = old_hog_data_path
            hog_suffix = ""  # Sem sufixo para modelos antigos
    
    print(f"\n{'='*60}")
    print(f"Configuração HOG: pixels_per_cell={hog_config.get('pixels_per_cell')}")
    print(f"Sufixo do experimento: {hog_suffix if hog_suffix else '(nenhum - dados antigos)'}")
    print(f"Caminho dos dados: {hog_data_path}")
    print(f"{'='*60}\n")
    
    models_path = Path(__file__).resolve().parents[2] / "models"
    models_path.mkdir(exist_ok=True)
    
    x1 = np.load(os.path.join(hog_data_path, "fold1", "X_hog.npy"))
    x2 = np.load(os.path.join(hog_data_path, "fold2", "X_hog.npy"))
    x3 = np.load(os.path.join(hog_data_path, "fold3", "X_hog.npy"))
    
    y1 = np.load(os.path.join(targets_path, "fold1", "y_targets.npy"))
    y2 = np.load(os.path.join(targets_path, "fold2", "y_targets.npy"))
    y3 = np.load(os.path.join(targets_path, "fold3", "y_targets.npy"))
    
    X_all = np.vstack((x1, x2, x3))
    y_all_strings = np.hstack((y1, y2, y3))
    
    le = LabelEncoder()
    y_all_encoded = le.fit_transform(y_all_strings)
    num_classes = len(le.classes_)
    
    print(f"\nDados carregados:")
    print(f"  Total de amostras: {len(X_all)}")
    print(f"  Dimensões das features: {X_all.shape[1]}")
    print(f"  Número de classes: {num_classes}")
    print(f"  Classes: {le.classes_}")
    
    # Normalizar features (importante para SVM)
    print("\nNormalizando features...")
    scaler = StandardScaler()
    X_all_scaled = scaler.fit_transform(X_all)
    print("Normalização concluída.\n")
    
    test_fold_indices = [0] * len(y1) + [1] * len(y2) + [2] * len(y3)
    ps = PredefinedSplit(test_fold=np.array(test_fold_indices))
    
    # Verificar se há problemas com os dados
    if np.any(np.isnan(X_all_scaled)) or np.any(np.isinf(X_all_scaled)):
        print("AVISO: Dados contêm NaN ou Inf! Isso pode causar problemas no treinamento.")
        X_all_scaled = np.nan_to_num(X_all_scaled, nan=0.0, posinf=1.0, neginf=-1.0)
    
    num_features = X_all_scaled.shape[1]
    print(f"AVISO: SVM com {num_features} features.")
    print("  - LinearSVC (kernel linear) é rápido e recomendado")
    print("  - SVC com RBF pode demorar vários minutos por fold e usar MUITA memória")
    print("  - Se o processo travar ou encerrar, defina SVM_FORCE_LINEAR=true")
    print("Por favor, aguarde... O treinamento está em andamento.\n")

    def objective(trial):
        trial_start = time.time()
        print(f"\n[Trial {trial.number}] Iniciando...")
        
        # Hiperparâmetros para SVM
        C = trial.suggest_float('C', 0.1, 100, log=True)
        
        # Para muitas features, kernels não-lineares são muito lentos
        # Vamos testar linear (rápido) e rbf (mais lento mas pode ser melhor)
        kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
        
        # Parâmetros adicionais para kernel poly (removido por ser muito lento)
        use_linear_svc = (kernel == 'linear')
        
        # Gamma só é necessário para kernels não-lineares
        gamma = None
        if not use_linear_svc:
            # Escolher tipo de gamma primeiro
            gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'numeric'])
            if gamma_type == 'numeric':
                gamma = trial.suggest_float('gamma_value', 1e-5, 1e-1, log=True)
            else:
                gamma = gamma_type
        
        if use_linear_svc:
            # LinearSVC tem problemas de threading no Windows que causam travamento
            # Usar SVC com kernel='linear' ao invés de LinearSVC para evitar o problema
            # SVC com kernel='linear' é um pouco mais lento mas não trava
            params_linear = {
                'C': C,
                'kernel': 'linear',
                'random_state': 42,
                'max_iter': 5000,
                'tol': 1e-3,
                'cache_size': 200,
                'verbose': False,
            }
            use_svc_linear = True  # Usar SVC ao invés de LinearSVC
            params = None  # Não usar params para kernel linear
        else:
            use_svc_linear = False
            params_linear = None
            # Para RBF, usar SVC normal
            params = {
                'C': C,
                'gamma': gamma,
                'kernel': kernel,
                'random_state': 42,
                'max_iter': 5000,
                'tol': 1e-3,
                'cache_size': 200,
                'verbose': False,
            }

        scores = []
        for fold_num, (train_idx, val_idx) in enumerate(ps.split(X_all_scaled, y_all_encoded), 1):
            fold_start = time.time()
            X_train_fold, X_val_fold = X_all_scaled[train_idx], X_all_scaled[val_idx]
            y_train_fold, y_val_fold = y_all_encoded[train_idx], y_all_encoded[val_idx]
            
            print(f"  [Trial {trial.number}] Fold {fold_num}/3 (treino: {len(X_train_fold)}, val: {len(X_val_fold)})...", end=' ', flush=True)
            
            if kernel == 'linear' and params_linear is not None:
                if use_svc_linear:
                    print(f"Params: C={params_linear['C']:.3f}, kernel=linear (SVC, evita travamento)...", end=' ', flush=True)
                else:
                    print(f"Params: C={params_linear['C']:.3f}, kernel=linear (LinearSVC)...", end=' ', flush=True)
            elif params is not None:
                print(f"Params: C={params['C']:.3f}, gamma={params['gamma']}, kernel={params['kernel']}...", end=' ', flush=True)
            else:
                print(f"Params: C={C:.3f}, kernel={kernel}...", end=' ', flush=True)
            
            # Verificar dados antes do treinamento
            if np.any(np.isnan(X_train_fold)) or np.any(np.isinf(X_train_fold)):
                print(f"\nAVISO: Dados do fold {fold_num} contêm NaN ou Inf. Corrigindo...")
                X_train_fold = np.nan_to_num(X_train_fold, nan=0.0, posinf=1.0, neginf=-1.0)
                X_val_fold = np.nan_to_num(X_val_fold, nan=0.0, posinf=1.0, neginf=-1.0)
            
            try:
                print("Criando modelo...", end=' ', flush=True)
                if use_svc_linear:
                    # Usar SVC com kernel='linear' ao invés de LinearSVC para evitar travamento
                    model = SVC(**params_linear)
                    print("Iniciando fit (SVC linear, evita travamento)...", end=' ', flush=True)
                elif use_linear_svc:
                    model = LinearSVC(**params_linear)
                    print("Iniciando fit (LinearSVC é rápido)...", end=' ', flush=True)
                else:
                    model = SVC(**params)
                    print("Iniciando fit (RBF pode demorar)...", end=' ', flush=True)
                
                fit_start = time.time()
                model.fit(X_train_fold, y_train_fold)
                fit_time = time.time() - fit_start
                print(f"treinado ({fit_time:.1f}s), ", end='', flush=True)
                sys.stdout.flush()
            except MemoryError as e:
                print(f"\nERRO DE MEMÓRIA no treinamento do fold {fold_num}: {e}")
                print("O SVM requer muita memória.")
                traceback.print_exc()
                return 0.0
            except KeyboardInterrupt:
                print(f"\nInterrompido pelo usuário durante o treinamento do fold {fold_num}")
                raise
            except Exception as e:
                print(f"\nErro no treinamento do fold {fold_num}: {type(e).__name__}: {e}")
                traceback.print_exc()
                return 0.0
            
            # Fazer predição com tratamento de erros detalhado
            try:
                # Verificar se o modelo foi treinado corretamente
                if not hasattr(model, 'predict'):
                    raise ValueError("Modelo não tem método predict")
                
                print("predição...", end=' ', flush=True)
                sys.stdout.flush()
                
                # Verificar dados de validação
                if X_val_fold.shape[0] == 0:
                    raise ValueError("Dados de validação vazios")
                
                pred_start = time.time()
                
                # Predição normal - SVC com kernel='linear' não tem problemas de threading
                preds = model.predict(X_val_fold)
                
                pred_time = time.time() - pred_start
                
                if pred_time > 10:
                    print(f"\nAVISO: Predição demorou {pred_time:.1f}s (muito lento!)", flush=True)
                
                print(f"predito ({pred_time:.1f}s), ", end='', flush=True)
                sys.stdout.flush()
                
                # Verificar se as predições são válidas
                if len(preds) != len(y_val_fold):
                    raise ValueError(f"Tamanho das predições ({len(preds)}) não corresponde ao tamanho dos labels ({len(y_val_fold)})")
                
                print("calculando acurácia...", end=' ', flush=True)
                sys.stdout.flush()
                acc = accuracy_score(y_val_fold, preds)
                scores.append(acc)
                
                fold_time = time.time() - fold_start
                print(f"acc={acc:.4f} (total: {fold_time:.1f}s)", flush=True)
            except MemoryError as e:
                print(f"\nERRO DE MEMÓRIA na predição do fold {fold_num}: {e}")
                traceback.print_exc()
                return 0.0
            except KeyboardInterrupt:
                print(f"\nInterrompido pelo usuário durante a predição do fold {fold_num}")
                raise
            except Exception as e:
                print(f"\nErro na predição do fold {fold_num}: {type(e).__name__}: {e}")
                traceback.print_exc()
                return 0.0
        
        accuracy_media = np.mean(scores)
        trial_time = time.time() - trial_start
        
        # Reportar para pruning com tratamento de erros
        try:
            print(f"  [Trial {trial.number}] Reportando resultado para Optuna...", end=' ', flush=True)
            sys.stdout.flush()
            trial.report(accuracy_media, step=0)
            print("OK, ", end='', flush=True)
            sys.stdout.flush()
            
            # Verificar pruning
            if trial.should_prune():
                print(f"PRUNED (muito ruim) - {trial_time:.1f}s", flush=True)
                raise optuna.TrialPruned()
            
            print(f"Concluído: acurácia média = {accuracy_media:.4f} ({trial_time:.1f}s)", flush=True)
        except optuna.TrialPruned:
            raise  # Re-raise pruning
        except Exception as e:
            print(f"\nErro ao reportar trial {trial.number}: {type(e).__name__}: {e}")
            traceback.print_exc()
            # Retornar mesmo assim para não perder o progresso
            print(f"  [Trial {trial.number}] Concluído (com erro no report): acurácia média = {accuracy_media:.4f} ({trial_time:.1f}s)")
        
        return accuracy_media
    
    # Usar sufixo no nome do estudo Optuna para evitar sobreposição
    study_name = f"svm_hog{hog_suffix}"
    storage_path = models_path / f"optuna_svm_study_hog{hog_suffix}.db"
    study = optuna.create_study(
        study_name=study_name,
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
               int(os.environ.get("SVM_HOG_N_TRIALS", 0)) or \
               int(yaml.safe_load(open(config_path)).get("train", {}).get("n_trials", 20))
    print(f"Total de trials: {n_trials}")
    print("Pressione Ctrl+C para parar a qualquer momento\n")
    
    try:
        print("Iniciando otimização Optuna...", flush=True)
        sys.stdout.flush()
        study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
        print("Otimização Optuna concluída com sucesso.", flush=True)
    except KeyboardInterrupt:
        print("\n\nInterrompido pelo usuário. Prosseguindo com o melhor resultado disponível...", flush=True)
    except MemoryError as e:
        print(f"\n\nERRO DE MEMÓRIA durante otimização: {e}", flush=True)
        print("O SVM requer muita memória.", flush=True)
        traceback.print_exc()
        if len(study.trials) == 0:
            print("Nenhum trial foi completado. Encerrando...", flush=True)
            sys.exit(1)
        print("Prosseguindo com os trials já completados...", flush=True)
    except SystemExit:
        raise  # Re-raise system exit
    except Exception as e:
        print(f"\n\nErro inesperado durante otimização: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        if len(study.trials) == 0:
            print("Nenhum trial foi completado. Encerrando...", flush=True)
            sys.exit(1)
        print("Prosseguindo com os trials já completados...", flush=True)
    
    print("Melhores hiperparâmetros:")
    print(study.best_params)
    print("Melhor acurácia:")
    print(study.best_value)
    
    best_params = study.best_params.copy()
    # Salvar melhores hiperparâmetros e melhor valor (com sufixo)
    best_params_path = models_path / f'svm_hog{hog_suffix}_best_params.json'
    with open(best_params_path, 'w', encoding='utf-8') as fp:
        json.dump(
            {
                "best_params": best_params,
                "best_value_accuracy": float(study.best_value)
            },
            fp,
            ensure_ascii=False,
            indent=2
        )
    print(f"Melhores hiperparâmetros salvos em: {best_params_path}")
    
    all_preds_encoded = []
    all_true_encoded = []
    fold_metrics = []
    
    print("\nTreinando modelo final...")
    modelos_por_fold = []
    
    # Determinar se deve usar LinearSVC baseado nos melhores parâmetros
    use_linear_svc_final = best_params.get('kernel') == 'linear'
    
    # Preparar parâmetros finais
    if use_linear_svc_final:
        final_params = {
            'C': best_params['C'],
            'random_state': 42,
            'max_iter': 5000,
            'tol': 1e-3,
            'dual': False,
            'verbose': 0,
        }
    else:
        # Remover parâmetros que não são do SVC
        final_params = best_params.copy()
        if 'gamma_type' in final_params:
            del final_params['gamma_type']
        if 'gamma_value' in final_params:
            # Se tinha gamma_value, usar ele; senão usar gamma direto
            if 'gamma' not in final_params:
                final_params['gamma'] = final_params.pop('gamma_value')
        final_params['random_state'] = 42
        final_params['max_iter'] = 5000
        final_params['tol'] = 1e-3
        final_params['cache_size'] = 200
        final_params['verbose'] = False
    
    for fold_num, (train_idx, test_idx) in enumerate(ps.split(X_all_scaled, y_all_encoded), 1):
        X_train, X_test = X_all_scaled[train_idx], X_all_scaled[test_idx]
        y_train, y_test = y_all_encoded[train_idx], y_all_encoded[test_idx]
        
        if use_linear_svc_final:
            best_model = LinearSVC(**final_params)
        else:
            best_model = SVC(**final_params)
        best_model.fit(X_train, y_train)
        
        preds = best_model.predict(X_test)
        caminho_modelo_fold = models_path / f'svm_hog{hog_suffix}_fold{fold_num}.joblib'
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
    plt.title(f'Matriz de Confusão SVM HOG (Agregada dos 3 Folds)\nAcurácia: {acc_total:.4f}')
    plt.ylabel('Rótulo Verdadeiro')
    plt.xlabel('Rótulo Predito')
    plt.tight_layout()
    plt.savefig(f'matriz_confusao_svm_hog{hog_suffix}.png')
    print(f"\nMatriz de confusão salva como 'matriz_confusao_svm_hog{hog_suffix}.png'")
    
    # Treinar modelo final com todos os dados
    if use_linear_svc_final:
        final_model = LinearSVC(**final_params)
    else:
        final_model = SVC(**final_params)
    final_model.fit(X_all_scaled, y_all_encoded)
    final_model_path = models_path / f'svm_hog{hog_suffix}_final.joblib'
    dump(final_model, final_model_path)
    
    # Salvar scaler e label encoder (com sufixo)
    dump(scaler, models_path / f'scaler_svm_hog{hog_suffix}.joblib')
    np.save(models_path / f'label_encoder_classes_svm_hog{hog_suffix}.npy', le.classes_)
    
    # Salvar resumo de métricas (com sufixo)
    metrics_summary_path = models_path / f'metrics_svm_hog{hog_suffix}.json'
    with open(metrics_summary_path, 'w', encoding='utf-8') as fp:
        json.dump(
            {
                "aggregate_accuracy": float(acc_total),
                "per_fold": fold_metrics,
                "label_classes": le.classes_.tolist()
            },
            fp,
            ensure_ascii=False,
            indent=2
        )
    
    print("\nModelos salvos:")
    for caminho in modelos_por_fold:
        print(f"  - {caminho}")
    print(f"  - {final_model_path}")
    print(f"Scaler salvo em {models_path / f'scaler_svm_hog{hog_suffix}.joblib'}")
    print(f"Classes do LabelEncoder salvas em {models_path / f'label_encoder_classes_svm_hog{hog_suffix}.npy'}")
    print(f"Métricas salvas em {metrics_summary_path}")

    return study.best_value, study.best_params
    
        
def main():
    train_model_svm_hog()

if __name__ == "__main__":
    main()

