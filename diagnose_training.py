"""
Script de diagnóstico para identificar problemas no treinamento SVM
"""
import sys
import traceback
import signal
import os

def signal_handler(signum, frame):
    """Captura sinais do sistema operacional"""
    print(f"\n\n{'='*60}")
    print(f"PROCESSO INTERROMPIDO POR SINAL DO SISTEMA: {signum}")
    print(f"{'='*60}")
    print(f"Sinal recebido: {signum}")
    print(f"Frame: {frame}")
    print("\nPossíveis causas:")
    print("1. Sistema operacional matou o processo (OOM killer)")
    print("2. Memória insuficiente")
    print("3. Timeout do sistema")
    print("4. Interrupção manual")
    traceback.print_stack(frame)
    sys.exit(1)

# Registrar handlers para sinais comuns
signal.signal(signal.SIGTERM, signal_handler)  # Terminação normal
if hasattr(signal, 'SIGKILL'):
    # SIGKILL não pode ser capturado, mas documentamos
    pass

print("Diagnóstico de treinamento SVM")
print("="*60)
print("\nEste script ajudará a identificar onde o treinamento está travando.")
print("\nVamos executar o treinamento com logging detalhado...\n")

# Verificar memória disponível
try:
    import psutil
    mem = psutil.virtual_memory()
    print(f"Memória total: {mem.total / (1024**3):.2f} GB")
    print(f"Memória disponível: {mem.available / (1024**3):.2f} GB")
    print(f"Memória usada: {mem.percent:.1f}%")
    if mem.available < 2 * (1024**3):
        print("\n⚠️  AVISO: Pouca memória disponível (< 2GB)")
        print("   Isso pode causar problemas no treinamento SVM")
except ImportError:
    print("(psutil não disponível - instale com: pip install psutil)")
except Exception as e:
    print(f"(Erro ao verificar memória: {e})")

print("\n" + "="*60)
print("Para executar o treinamento com diagnóstico completo:")
print("  python src/models/train_model_svm_hog.py")
print("\nSe o processo travar, verifique:")
print("  1. Uso de memória no Gerenciador de Tarefas")
print("  2. Logs de erro no terminal")
print("  3. Se há mensagens de 'ERRO DE MEMÓRIA'")
print("="*60)


