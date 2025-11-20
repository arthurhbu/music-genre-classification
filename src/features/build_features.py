from pathlib import Path
import os 
import numpy as np
# import skimage.io as io
from skimage.feature import hog
import yaml
import pywt
from PIL import Image
import pandas as pd

def create_wavelet_decomposition_features(image: np.ndarray, wavelet_config: dict) -> tuple:
    """
    Realiza decomposição wavelet 2D da imagem.
    
    A função pywt.dwt2() realiza uma decomposição discreta wavelet 2D que divide
    a imagem em 4 sub-bandas:
    - LL: Aproximação (baixa frequência em ambas direções)
    - LH: Detalhes horizontais (alta frequência horizontal, baixa vertical)
    - HL: Detalhes verticais (baixa frequência horizontal, alta vertical)
    - HH: Detalhes diagonais (alta frequência em ambas direções)
    
    Args:
        image: Array numpy 2D representando a imagem em escala de cinza
        wavelet_config: Dicionário com configurações da wavelet (wavelet, mode)
        
    Returns:
        Tupla (LL, (LH, HL, HH)) com os coeficientes de decomposição
    """
    try:
        mode = wavelet_config.get("mode", "symmetric")
        
        coeffs = pywt.dwt2(image, wavelet_config["wavelet"], mode=mode)
        LL, (LH, HL, HH) = coeffs
        
        return LL, (LH, HL, HH)
    except Exception as e:
        print(f"Error creating wavelet decomposition features: {e}")
        return None, (None, None, None)
    
def normalize_wavelet_coefficient(coeff: np.ndarray) -> np.ndarray:
    """
    Normaliza coeficiente wavelet para formato adequado ao HOG.
    
    Os coeficientes wavelet podem ter valores negativos e precisam ser
    normalizados para valores positivos antes de aplicar HOG.
    
    Args:
        coeff: Array numpy com coeficientes wavelet
        
    Returns:
        Array numpy normalizado (valores entre 0 e 255, tipo uint8)
    """
    # Fazer uma cópia para não modificar o original
    coeff = coeff.copy()
    
    # Verificar se há NaN ou Inf
    if np.any(np.isnan(coeff)) or np.any(np.isinf(coeff)):
        # Substituir NaN e Inf por 0
        coeff = np.nan_to_num(coeff, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Usar valor absoluto (coeficientes wavelet podem ser negativos)
    coeff_abs = np.abs(coeff)
    
    # Normalizar para 0-255 usando min-max normalization
    coeff_min = coeff_abs.min()
    coeff_max = coeff_abs.max()
    
    if coeff_max > coeff_min:
        # Normalização min-max: (x - min) / (max - min) * 255
        coeff_normalized = ((coeff_abs - coeff_min) / (coeff_max - coeff_min)) * 255
    else:
        # Se todos os valores forem iguais (incluindo zero), retornar array de zeros
        coeff_normalized = np.zeros_like(coeff_abs)
    
    # Converter para uint8 (formato esperado pelo HOG)
    coeff_uint8 = np.clip(coeff_normalized, 0, 255).astype(np.uint8)
    
    return coeff_uint8


def create_wavelet_and_hog_features(hog_config: dict, wavelet_decomposition: tuple) -> np.ndarray:
    """
    Cria features HOG a partir dos coeficientes de decomposição wavelet.
    
    Args:
        hog_config: Dicionário com configurações do HOG
        wavelet_decomposition: Tupla (LH, HL, HH) com os coeficientes de detalhe da wavelet
        
    Returns:
        Array numpy com features HOG concatenadas
    """
    LH, HL, HH = wavelet_decomposition
    
    # Validação: verificar se os coeficientes não são None
    if LH is None or HL is None or HH is None:
        raise ValueError("Coeficientes wavelet não podem ser None")
    
    # Normalizar coeficientes wavelet para formato adequado ao HOG
    LH_normalized = normalize_wavelet_coefficient(LH)
    HL_normalized = normalize_wavelet_coefficient(HL)
    HH_normalized = normalize_wavelet_coefficient(HH)
    
    # Convert list to tuple if needed (YAML loads lists as Python lists)
    pixels_per_cell = tuple(hog_config["pixels_per_cell"])
    cells_per_block = tuple(hog_config["cells_per_block"])
    
    # Extrair features HOG de cada coeficiente de detalhe normalizado
    # LH: detalhes horizontais (alta frequência horizontal)
    hog_features_lh = hog(
        LH_normalized,
        orientations=hog_config["orientations"],
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        transform_sqrt=hog_config["transform_sqrt"],
        visualize=hog_config["visualize"],
    )
    
    # HL: detalhes verticais (alta frequência vertical)
    hog_features_hl = hog(
        HL_normalized,
        orientations=hog_config["orientations"],
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        transform_sqrt=hog_config["transform_sqrt"],
        visualize=hog_config["visualize"],
    )
    
    # HH: detalhes diagonais (alta frequência diagonal)
    # Incluindo HH para capturar mais informações texturais
    hog_features_hh = hog(
        HH_normalized,
        orientations=hog_config["orientations"],
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        transform_sqrt=hog_config["transform_sqrt"],
        visualize=hog_config["visualize"],
    )
    
    # Verificar se há NaN nos resultados
    if np.any(np.isnan(hog_features_lh)) or np.any(np.isnan(hog_features_hl)) or np.any(np.isnan(hog_features_hh)):
        raise ValueError("NaN encontrado nas features HOG. Verifique os coeficientes wavelet e parâmetros do HOG.")
    
    # Concatenar todas as features HOG
    final_features_vector = np.concatenate([hog_features_lh, hog_features_hl, hog_features_hh])
    return final_features_vector
    
    
def create_hog_features(img: np.ndarray, hog_config: dict) -> np.ndarray:
    """
    Cria features HOG diretamente da imagem.
    
    Args:
        img: Array numpy 2D representando a imagem em escala de cinza
        hog_config: Dicionário com configurações do HOG
        
    Returns:
        Array numpy com features HOG
    """
    # Convert list to tuple if needed (YAML loads lists as Python lists)
    pixels_per_cell = tuple(hog_config["pixels_per_cell"])
    cells_per_block = tuple(hog_config["cells_per_block"])
    
    hog_features = hog(
        img,
        orientations=hog_config["orientations"],
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        transform_sqrt=hog_config["transform_sqrt"],
        visualize=hog_config["visualize"],
    )
    return hog_features

def get_hog_suffix(hog_config: dict) -> str:
    """
    Gera um sufixo baseado nos parâmetros HOG para diferenciar experimentos.
    Exemplo: pixels_per_cell=[64, 64] -> "_64x64"
    """
    pixels_per_cell = hog_config.get("pixels_per_cell", [128, 128])
    if isinstance(pixels_per_cell, list) and len(pixels_per_cell) >= 2:
        return f"_{pixels_per_cell[0]}x{pixels_per_cell[1]}"
    return "_default"

def main():
    
    config_path = Path(__file__).resolve().parents[2] / "config.yml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    wavelet_config = config["wavelet_config"]
    wavelet_config_db4 = wavelet_config["config_1"]
    wavelet_config_haar = wavelet_config["config_2"]
    raw_data_path = config["data"]["raw_data_path"]
    hog_config = config["hog_config"]
    
    # Gerar sufixo baseado na configuração HOG
    hog_suffix = get_hog_suffix(hog_config)
    print(f"\nConfiguração HOG detectada: pixels_per_cell={hog_config.get('pixels_per_cell')}")
    print(f"Sufixo para separar experimentos: {hog_suffix}")
    print(f"Os dados serão salvos em diretórios com este sufixo para evitar sobreposição.\n")
    
    for folder in os.listdir(raw_data_path):
        # Inicializar arrays ANTES do loop de gêneros para acumular todos os dados
        X_wavelet_db4_hog = []
        X_wavelet_haar_hog = []
        X_hog = []
        y_targets = []
        
        wavelet_db4_hog_path = os.path.join(config["data"]["wavelet_db4_hog_data_path"], folder)
        wavelet_haar_hog_path = os.path.join(config["data"]["wavelet_haar_hog_data_path"], folder)
        # Adicionar sufixo ao caminho HOG para diferenciar experimentos
        base_hog_path = config["data"]["hog_data_path"]
        if base_hog_path.endswith("/"):
            base_hog_path = base_hog_path[:-1]
        hog_path = os.path.join(f"{base_hog_path}{hog_suffix}", folder)
        targets_path = os.path.join(config["data"]["targets_path"], folder)
        
        os.makedirs(wavelet_db4_hog_path, exist_ok=True)
        os.makedirs(wavelet_haar_hog_path, exist_ok=True)
        os.makedirs(hog_path, exist_ok=True)
        os.makedirs(targets_path, exist_ok=True)
        
        # Processar todos os gêneros no fold
        for music_type_folder in os.listdir(os.path.join(raw_data_path, folder)):
            for file in os.listdir(os.path.join(raw_data_path, folder, music_type_folder)):
                print(f"Processing {folder}/{music_type_folder}/{file}...")
                
                y_targets.append(music_type_folder)
                
                # Criação de wavelet db4 + hog
                img_pil = Image.open(os.path.join(raw_data_path, folder, music_type_folder, file))
                img = np.array(img_pil.convert("L"))
    
                # Realizar decomposição wavelet
                LL_wavelet_db4, (LH_wavelet_db4, HL_wavelet_db4, HH_wavelet_db4) = create_wavelet_decomposition_features(img, wavelet_config_db4)
                
                vector_features_wavelet_db4_hog = create_wavelet_and_hog_features(hog_config, (LH_wavelet_db4, HL_wavelet_db4, HH_wavelet_db4))
                X_wavelet_db4_hog.append(vector_features_wavelet_db4_hog)
                
                #Criação de wavelet haar + hog
                LL_wavelet_haar, (LH_wavelet_haar, HL_wavelet_haar, HH_wavelet_haar) = create_wavelet_decomposition_features(img, wavelet_config_haar)
                
                vector_features_wavelet_haar_hog = create_wavelet_and_hog_features(hog_config, (LH_wavelet_haar, HL_wavelet_haar, HH_wavelet_haar))
                X_wavelet_haar_hog.append(vector_features_wavelet_haar_hog)
                
                #Criação de somente com hog
                vector_features_hog = create_hog_features(img, hog_config)
                X_hog.append(vector_features_hog)
        
        # Converter para arrays numpy e salvar APÓS processar todos os gêneros
        X_wavelet_db4_hog = np.array(X_wavelet_db4_hog)
        X_wavelet_haar_hog = np.array(X_wavelet_haar_hog)
        X_hog = np.array(X_hog)
        
        y_targets = np.array(y_targets)
        
        np.save(os.path.join(wavelet_db4_hog_path, "X_wavelet_db4_hog.npy"), X_wavelet_db4_hog)
        np.save(os.path.join(wavelet_haar_hog_path, "X_wavelet_haar_hog.npy"), X_wavelet_haar_hog)
        np.save(os.path.join(hog_path, "X_hog.npy"), X_hog)
        np.save(os.path.join(targets_path, "y_targets.npy"), y_targets)
            

if __name__ == "__main__":
    main()