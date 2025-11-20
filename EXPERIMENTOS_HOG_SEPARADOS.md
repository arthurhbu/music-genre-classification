# Separação Automática de Experimentos HOG

## Problema Resolvido

**Antes:** Se você testasse com HOG 64x64 e depois com HOG 128x128 (ou vice-versa), os resultados seriam **sobrepostos**, perdendo os dados anteriores.

**Agora:** Os experimentos são **automaticamente separados** usando sufixos baseados nos parâmetros HOG.

## Como Funciona

### 1. Sufixo Automático

O sistema gera automaticamente um sufixo baseado em `pixels_per_cell`:
- `pixels_per_cell: [64, 64]` → sufixo `_64x64`
- `pixels_per_cell: [128, 128]` → sufixo `_128x128`

### 2. Separação de Dados

**Dados de features:**
- HOG 64x64: `data/spectogram_hog_data_64x64/fold*/X_hog.npy`
- HOG 128x128: `data/spectogram_hog_data_128x128/fold*/X_hog.npy`

### 3. Separação de Modelos

**Modelos treinados:**
- HOG 64x64: 
  - `models/svm_hog_64x64_fold1.joblib`
  - `models/svm_hog_64x64_best_params.json`
  - `models/optuna_svm_study_hog_64x64.db`
- HOG 128x128:
  - `models/svm_hog_128x128_fold1.joblib`
  - `models/svm_hog_128x128_best_params.json`
  - `models/optuna_svm_study_hog_128x128.db`

## Como Usar

### Testar com HOG 64x64

1. Edite `config.yml`:
```yaml
hog_config:
  pixels_per_cell: [64, 64]  # Mudar de [128, 128] para [64, 64]
```

2. Gere as features:
```bash
python -m src.features.build_features
```
Os dados serão salvos em `data/spectogram_hog_data_64x64/`

3. Treine o modelo:
```bash
python -m src.models.train_model_svm_hog
```
Os modelos serão salvos com sufixo `_64x64`

### Testar com HOG 128x128

1. Edite `config.yml`:
```yaml
hog_config:
  pixels_per_cell: [128, 128]  # Voltar para [128, 128]
```

2. Gere as features:
```bash
python -m src.features.build_features
```
Os dados serão salvos em `data/spectogram_hog_data_128x128/`

3. Treine o modelo:
```bash
python -m src.models.train_model_svm_hog
```
Os modelos serão salvos com sufixo `_128x128`

## Vantagens

✅ **Sem sobreposição:** Cada configuração HOG mantém seus próprios dados e modelos  
✅ **Automático:** Não precisa renomear arquivos manualmente  
✅ **Organizado:** Fácil comparar resultados entre diferentes configurações  
✅ **Seguro:** Dados anteriores não são perdidos ao testar novas configurações  

## Estrutura de Arquivos Resultante

```
data/
├── spectogram_hog_data_64x64/     # Dados HOG 64x64
│   ├── fold1/X_hog.npy
│   ├── fold2/X_hog.npy
│   └── fold3/X_hog.npy
└── spectogram_hog_data_128x128/   # Dados HOG 128x128
    ├── fold1/X_hog.npy
    ├── fold2/X_hog.npy
    └── fold3/X_hog.npy

models/
├── svm_hog_64x64_fold1.joblib
├── svm_hog_64x64_best_params.json
├── optuna_svm_study_hog_64x64.db
├── svm_hog_128x128_fold1.joblib
├── svm_hog_128x128_best_params.json
└── optuna_svm_study_hog_128x128.db
```

## Nota Importante

⚠️ **Dados existentes:** Os dados já gerados em `data/spectogram_hog_data/` (sem sufixo) continuarão funcionando, mas serão tratados como configuração padrão. Para manter compatibilidade, você pode:

1. Renomear manualmente: `data/spectogram_hog_data/` → `data/spectogram_hog_data_128x128/`
2. Ou simplesmente gerar novamente com a configuração desejada

