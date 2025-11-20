# Relatório Completo - Classificação de Gêneros Musicais com SVM e HOG

## 📋 Informações Gerais do Teste

**Data do Teste:** 16 de Novembro de 2025  
**Modelo:** Support Vector Machine (SVM)  
**Features:** Histogram of Oriented Gradients (HOG)  
**Configuração HOG:** pixels_per_cell = [128, 128]

---

## 🎯 Configuração do Experimento

### Configuração HOG (Histogram of Oriented Gradients)

```yaml
hog_config:
  orientations: 9              # Número de bins de orientação (0-180 graus)
  pixels_per_cell: [128, 128]  # Tamanho da célula em pixels (REDUZIDO de [64,64])
  cells_per_block: [2, 2]      # Número de células por bloco
  transform_sqrt: True         # Aplicar transformação sqrt para normalização
  visualize: False             # Não gerar visualização
```

**Motivo da Redução:** 
- Originalmente: 12,960 features (pixels_per_cell=[64,64])
- Reduzido para: **540 features** (pixels_per_cell=[128,128])
- **Redução de ~96%** para tornar o treinamento viável

### Dados do Dataset

- **Total de amostras:** 900
- **Número de classes:** 10 gêneros musicais
- **Classes:** axe, bachata, bolero, forro, gaucha, merengue, pagode, salsa, sertaneja, tango
- **Divisão:** 3 folds (fold1, fold2, fold3)
- **Tamanho das imagens:** 800x513 pixels (espectrogramas)

---

## 🤖 Modelo SVM Utilizado

### Tipo de Modelo

**SVC (Support Vector Classification)** do scikit-learn com kernel RBF (Radial Basis Function)

**Observação Importante:** 
- Inicialmente tentamos usar `LinearSVC` para kernel linear (mais rápido)
- **Problema encontrado:** LinearSVC travava na predição no Windows (bug conhecido de threading)
- **Solução implementada:** Usar `SVC` com `kernel='linear'` quando necessário (mais lento mas estável)
- Para kernel RBF, sempre usamos `SVC` (funcionou perfeitamente)

### Hiperparâmetros Otimizados (Melhores Resultados)

```python
{
    "C": 7.540985619399104,      # Parâmetro de regularização
    "kernel": "rbf",              # Kernel Radial Basis Function
    "gamma_type": "scale"         # Gamma = 1 / (n_features * X.var())
}
```

**Parâmetros Completos do Modelo Final:**
```python
SVC(
    C=7.540985619399104,
    kernel='rbf',
    gamma='scale',                # Calculado automaticamente: 1/(n_features * variance)
    random_state=42,              # Semente para reprodutibilidade
    max_iter=5000,                # Máximo de iterações
    tol=1e-3,                     # Tolerância para convergência
    cache_size=200,               # Cache em MB para acelerar
    verbose=False
)
```

---

## 📊 Processo de Otimização (Optuna)

### Configuração da Otimização

- **Framework:** Optuna
- **Número de trials:** 20 (configurável)
- **Método de busca:** Tree-structured Parzen Estimator (TPE)
- **Direção:** Maximizar acurácia
- **Pruner:** MedianPruner
  - `n_startup_trials`: 3
  - `n_warmup_steps`: 0
  - `interval_steps`: 1

### Espaço de Busca de Hiperparâmetros

```python
# Parâmetro C (regularização)
C: float, range [0.1, 100], distribuição log-uniforme

# Tipo de kernel
kernel: categorical ['linear', 'rbf']

# Gamma (apenas para kernels não-lineares)
gamma_type: categorical ['scale', 'auto', 'numeric']
gamma_value: float, range [1e-5, 1e-1], distribuição log-uniforme (se numeric)
```

### Resultados da Otimização

**Melhor Trial (Trial 14):**
- **Acurácia média:** 69.67%
- **Parâmetros:** C=7.541, kernel='rbf', gamma='scale'
- **Tempo:** ~0.3s por trial

**Distribuição de Resultados:**
- Melhor acurácia: 69.67%
- Pior acurácia válida: ~58%
- Trials prunados (muito ruins): 3 trials
- Total de trials executados: 22

---

## 🎯 Resultados Finais do Modelo

### Performance por Fold

| Fold | Acurácia | Observações |
|------|----------|------------|
| Fold 1 | 67.33% | Menor performance |
| Fold 2 | 70.67% | Melhor performance |
| Fold 3 | 71.00% | Melhor performance |
| **Média** | **69.67%** | **Resultado consolidado** |

### Relatório de Classificação Detalhado

```
              precision    recall  f1-score   support

         axe       0.54      0.61      0.58        90
     bachata       0.91      0.88      0.89        90
      bolero       0.60      0.71      0.65        90
       forro       0.64      0.62      0.63        90
      gaucha       0.54      0.48      0.51        90
    merengue       0.88      0.86      0.87        90
      pagode       0.69      0.64      0.67        90
       salsa       0.64      0.67      0.65        90
   sertaneja       0.65      0.58      0.61        90
       tango       0.90      0.92      0.91        90

    accuracy                           0.70       900
   macro avg       0.70      0.70      0.70       900
weighted avg       0.70      0.70      0.70       900
```

### Análise por Classe

**Melhor Performance:**
- **Tango:** 90% precision, 92% recall (F1: 0.91)
- **Bachata:** 91% precision, 88% recall (F1: 0.89)
- **Merengue:** 88% precision, 86% recall (F1: 0.87)

**Classes com Dificuldade:**
- **Axe:** 54% precision, 61% recall (F1: 0.58)
- **Gaucha:** 54% precision, 48% recall (F1: 0.51)

**Classes Intermediárias:**
- Bolero, Forro, Pagode, Salsa, Sertaneja: 60-69% de precisão

---

## 🔧 Detalhes Técnicos do Processo

### Pipeline Completo

1. **Extração de Features HOG:**
   - Carregamento das imagens (espectrogramas) em escala de cinza
   - Aplicação de HOG com pixels_per_cell=[128,128]
   - Resultado: 540 features por amostra

2. **Normalização:**
   - StandardScaler (média=0, desvio padrão=1)
   - Importante para SVM que é sensível à escala

3. **Divisão dos Dados:**
   - PredefinedSplit com 3 folds
   - Cada fold: 600 amostras treino, 300 validação

4. **Otimização de Hiperparâmetros:**
   - Optuna com 20 trials
   - Validação cruzada com 3 folds
   - Seleção do melhor conjunto de parâmetros

5. **Treinamento Final:**
   - Modelo treinado com melhores parâmetros em cada fold
   - Modelos salvos: svm_hog_fold1.joblib, svm_hog_fold2.joblib, svm_hog_fold3.joblib
   - Modelo final treinado com todos os dados: svm_hog_final.joblib

### Arquivos Gerados

```
models/
├── svm_hog_best_params.json          # Melhores hiperparâmetros
├── svm_hog_fold1.joblib              # Modelo do fold 1
├── svm_hog_fold2.joblib              # Modelo do fold 2
├── svm_hog_fold3.joblib              # Modelo do fold 3
├── svm_hog_final.joblib              # Modelo final (todos os dados)
├── scaler_svm_hog.joblib             # Normalizador
├── label_encoder_classes_svm_hog.npy # Classes do label encoder
├── optuna_svm_study_hog.db           # Banco de dados Optuna
└── RELATORIO_COMPLETO_SVM_HOG.md     # Este relatório
```

---

## 📚 Explicação Técnica do SVM

### O que é SVM?

**Support Vector Machine (SVM)** é um algoritmo de aprendizado supervisionado usado para classificação e regressão. O objetivo é encontrar o hiperplano ótimo que separa as classes com a maior margem possível.

### Kernel RBF (Radial Basis Function)

O kernel RBF usado neste experimento é definido como:

```
K(x, x') = exp(-γ ||x - x'||²)
```

Onde:
- **γ (gamma):** Controla a influência de cada exemplo de treinamento
  - Valores altos: decisão mais complexa, pode overfitting
  - Valores baixos: decisão mais suave, pode underfitting
  - **'scale':** γ = 1 / (n_features * variance(X))

- **C:** Parâmetro de regularização
  - Controla o trade-off entre maximizar a margem e minimizar o erro
  - Valores altos: menos tolerante a erros, pode overfitting
  - Valores baixos: mais tolerante, pode underfitting
  - **Valor ótimo encontrado: 7.54**

### Por que RBF foi melhor que Linear?

- **Kernel Linear:** Assume separabilidade linear
- **Kernel RBF:** Pode capturar relações não-lineares complexas
- Para espectrogramas musicais, padrões não-lineares são importantes
- RBF permite capturar similaridades complexas entre diferentes gêneros

### Vantagens do SVM

1. **Eficaz em espaços de alta dimensão** (540 features)
2. **Bom com dados não-lineares** (kernel RBF)
3. **Robusto a overfitting** (com regularização adequada)
4. **Memória eficiente** (usa apenas support vectors)

### Desvantagens/Desafios Enfrentados

1. **Sensível à escala** (resolvido com StandardScaler)
2. **Pode ser lento com muitos dados** (resolvido reduzindo features)
3. **LinearSVC tem bugs no Windows** (resolvido usando SVC)

---

## 🔍 Análise dos Resultados

### Por que 69.67% de Acurácia?

1. **Features Reduzidas:** Redução de 12,960 para 540 features pode ter removido informações importantes
2. **Complexidade do Problema:** 10 classes é um problema multiclasse desafiador
3. **Similaridade entre Gêneros:** Alguns gêneros (axe, gaucha) são mais difíceis de distinguir
4. **Tamanho do Dataset:** 900 amostras (90 por classe) pode ser limitado

### Classes Bem Classificadas

- **Tango, Bachata, Merengue:** Gêneros com características rítmicas distintas
- Provavelmente têm padrões espectrais mais únicos

### Classes com Dificuldade

- **Axe, Gaucha:** Menor precisão e recall
- Podem ter características espectrais similares a outros gêneros
- Pode precisar de mais dados ou features diferentes

---

## 💡 Melhorias Possíveis

1. **Aumentar número de trials:** Explorar mais o espaço de hiperparâmetros
2. **Testar outras configurações HOG:** 
   - pixels_per_cell=[96,96] (meio termo)
   - Mais orientations
3. **Feature Engineering:**
   - Combinar HOG com outras features (MFCC, chroma, etc.)
   - Usar wavelets antes do HOG (já implementado no código)
4. **Ensemble Methods:**
   - Combinar múltiplos modelos
   - Voting ou stacking
5. **Mais Dados:**
   - Aumentar o dataset
   - Data augmentation

---

## 📝 Conclusão

Este experimento demonstrou que:

✅ **SVM com HOG é viável** para classificação de gêneros musicais  
✅ **Redução de features** (pixels_per_cell=[128,128]) tornou o treinamento prático  
✅ **Kernel RBF** foi superior ao linear para este problema  
✅ **Acurácia de 69.67%** é um resultado razoável para 10 classes  
✅ **Problemas técnicos resolvidos:** LinearSVC bug, memória, threading  

O modelo está pronto para uso e pode ser melhorado com as sugestões acima.

---

## 📅 Informações de Execução

- **Script:** `src/models/train_model_svm_hog.py`
- **Configuração:** `config.yml`
- **Ambiente:** Python com scikit-learn, optuna, numpy
- **Tempo total:** ~6 segundos para 20 trials
- **Memória:** Eficiente com 540 features

---

**Relatório gerado automaticamente pelo sistema de treinamento**


