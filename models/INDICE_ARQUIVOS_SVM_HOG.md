# Índice de Arquivos - Experimento SVM HOG

## 📁 Arquivos Gerados pelo Treinamento

### 🤖 Modelos Treinados

1. **svm_hog_fold1.joblib**
   - Modelo SVM treinado no Fold 1
   - Usado para validação cruzada
   - Pode ser carregado com: `joblib.load('svm_hog_fold1.joblib')`

2. **svm_hog_fold2.joblib**
   - Modelo SVM treinado no Fold 2
   - Usado para validação cruzada
   - Pode ser carregado com: `joblib.load('svm_hog_fold2.joblib')`

3. **svm_hog_fold3.joblib**
   - Modelo SVM treinado no Fold 3
   - Usado para validação cruzada
   - Pode ser carregado com: `joblib.load('svm_hog_fold3.joblib')`

4. **svm_hog_final.joblib** (se existir)
   - Modelo final treinado com TODOS os dados (900 amostras)
   - Usado para predições em produção
   - Pode ser carregado com: `joblib.load('svm_hog_final.joblib')`

### ⚙️ Arquivos de Configuração e Preprocessamento

5. **svm_hog_best_params.json**
   - Melhores hiperparâmetros encontrados pela otimização
   - Contém: C, kernel, gamma_type
   - Formato JSON para fácil leitura

6. **scaler_svm_hog.joblib**
   - Normalizador StandardScaler usado no treinamento
   - **IMPORTANTE:** Deve ser usado nas mesmas features de teste
   - Carregar com: `joblib.load('scaler_svm_hog.joblib')`

7. **label_encoder_classes_svm_hog.npy**
   - Classes do LabelEncoder
   - Usado para converter números em nomes de classes
   - Carregar com: `np.load('label_encoder_classes_svm_hog.npy')`

### 📊 Banco de Dados de Otimização

8. **optuna_svm_study_hog.db**
   - Banco de dados SQLite com todos os trials da otimização
   - Pode ser carregado com Optuna para análise posterior
   - Contém histórico completo de todos os 20+ trials

### 📝 Documentação

9. **RELATORIO_COMPLETO_SVM_HOG.md**
   - Relatório completo e detalhado do experimento
   - Inclui explicações técnicas, resultados, análise
   - Formato Markdown para fácil leitura

10. **resultados_consolidados_svm_hog.json**
    - Todos os resultados em formato JSON estruturado
    - Fácil de processar programaticamente
    - Inclui todas as métricas, configurações, resultados

11. **RESUMO_EXECUTIVO_SVM_HOG.txt**
    - Resumo rápido dos resultados principais
    - Formato texto simples
    - Ideal para visualização rápida

12. **INDICE_ARQUIVOS_SVM_HOG.md** (este arquivo)
    - Índice de todos os arquivos gerados
    - Descrição de cada arquivo

---

## 🔄 Como Usar os Modelos para Predição

```python
import numpy as np
from joblib import load
from sklearn.preprocessing import StandardScaler

# Carregar modelo
model = load('models/svm_hog_fold1.joblib')

# Carregar normalizador
scaler = load('models/scaler_svm_hog.joblib')

# Carregar classes
classes = np.load('models/label_encoder_classes_svm_hog.npy')

# Preparar dados (assumindo que você já tem features HOG)
# X_test deve ter 540 features
X_test_scaled = scaler.transform(X_test)

# Fazer predição
predictions = model.predict(X_test_scaled)

# Converter números para nomes de classes
predicted_classes = classes[predictions]
```

---

## 📋 Checklist de Arquivos

- [x] svm_hog_fold1.joblib
- [x] svm_hog_fold2.joblib
- [x] svm_hog_fold3.joblib
- [ ] svm_hog_final.joblib (verificar se foi gerado)
- [x] svm_hog_best_params.json
- [ ] scaler_svm_hog.joblib (verificar se foi gerado)
- [ ] label_encoder_classes_svm_hog.npy (verificar se foi gerado)
- [x] optuna_svm_study_hog.db
- [x] RELATORIO_COMPLETO_SVM_HOG.md
- [x] resultados_consolidados_svm_hog.json
- [x] RESUMO_EXECUTIVO_SVM_HOG.txt
- [x] INDICE_ARQUIVOS_SVM_HOG.md

---

## 💡 Notas Importantes

1. **Todos os modelos usam as mesmas configurações:**
   - pixels_per_cell=[128, 128]
   - 540 features HOG
   - Normalização StandardScaler

2. **Para reproduzir resultados:**
   - Use o mesmo scaler
   - Use as mesmas configurações HOG
   - Use os mesmos hiperparâmetros

3. **Para predição em novos dados:**
   - Extraia features HOG com pixels_per_cell=[128, 128]
   - Normalize com o scaler salvo
   - Use o modelo final (svm_hog_final.joblib) se disponível

---

**Última atualização:** 16 de Novembro de 2025


