# Diagnóstico de Problemas no Treinamento SVM

## 🔍 O que foi implementado para identificar problemas

### 1. **Logging Detalhado**
Agora o script mostra exatamente onde está em cada etapa:
- ✅ "Criando modelo..."
- ✅ "Iniciando fit..."
- ✅ "treinado (X.Xs)"
- ✅ "predição..."
- ✅ "predito (X.Xs)"
- ✅ "calculando acurácia..."
- ✅ "acc=X.XXXX"

### 2. **Tratamento de Erros Robusto**
- ✅ Captura de `MemoryError` (falta de memória)
- ✅ Captura de `KeyboardInterrupt` (interrupção manual)
- ✅ Captura de qualquer exceção com traceback completo
- ✅ Mensagens de erro claras indicando onde falhou

### 3. **Captura de Sinais do Sistema**
- ✅ Handler para `SIGTERM` (quando o sistema mata o processo)
- ✅ Mensagem clara quando o processo é morto pelo sistema operacional
- ✅ Identificação de possíveis causas (OOM killer, falta de memória, etc.)

### 4. **Flush de Output**
- ✅ Todos os prints usam `flush=True` para garantir que apareçam imediatamente
- ✅ `sys.stdout.flush()` em pontos críticos

## 🐛 Como identificar o problema agora

Quando você executar o treinamento, você verá mensagens detalhadas:

### Se travar durante o treinamento:
```
[Trial X] Fold Y/3... Params: C=..., kernel=linear...
Criando modelo... Iniciando fit (LinearSVC é rápido)... [TRAVA AQUI]
```
**Causa provável**: Problema de memória ou travamento no sklearn

### Se travar durante a predição:
```
treinado (2.0s), predição... [TRAVA AQUI]
```
**Causa provável**: Problema na predição (menos comum)

### Se o processo for morto pelo sistema:
```
PROCESSO INTERROMPIDO POR SINAL DO SISTEMA: 15
Sinal recebido: 15
Possíveis causas:
1. Sistema operacional matou o processo (falta de memória)
2. Memória insuficiente (OOM killer)
...
```
**Causa provável**: Sistema operacional matou o processo por falta de memória

### Se houver erro de memória:
```
ERRO DE MEMÓRIA no treinamento do fold X: ...
O SVM requer muita memória.
```
**Causa provável**: Falta de memória RAM

## 📊 O que observar

1. **Última mensagem antes de travar**: Isso indica onde está o problema
2. **Tempo de execução**: Se demora muito em uma etapa específica
3. **Uso de memória**: Verifique no Gerenciador de Tarefas se a memória está esgotando
4. **Mensagens de erro**: Agora todas aparecerão claramente

## 🚀 Próximos passos

1. Execute o treinamento novamente:
   ```bash
   python src/models/train_model_svm_hog.py
   ```

2. Observe as mensagens e identifique onde trava

3. Se travar, verifique:
   - Gerenciador de Tarefas → Memória usada
   - Última mensagem antes de travar
   - Se há mensagens de erro

4. Se continuar travando, use apenas kernel linear:
   ```powershell
   $env:SVM_FORCE_LINEAR="true"
   python src/models/train_model_svm_hog.py
   ```

## 💡 Dicas

- Com 540 features (após aumentar pixels_per_cell), o treinamento deve ser muito mais rápido
- LinearSVC é muito mais eficiente que SVC com RBF
- Se ainda tiver problemas, considere aumentar ainda mais o `pixels_per_cell` para [160, 160]


