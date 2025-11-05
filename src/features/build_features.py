from pathlib import Path
import os 
import numpy as np
import skimage.io as io
import yaml
# import pywt

def create_wavelet_decomposition_features(image: np.ndarray, wavelet_config: dict) -> tuple:
    try:
        mode = wavelet_config.get("mode", "symmetric") 
        coeffs = pywt.dwt2(image, wavelet_config["wavelet"], mode=mode)
        LL, (LH, HL, HH) = coeffs
        return LL, LH, HL, HH
    except Exception as e:
        print(f"Error creating wavelet decomposition features: {e}")
        return None, None, None, None
    
def create_wavelet_and_hog_features(data_path: str, wavelet_config: str, hog_config: str) -> None:
    ...
    
def create_hog_features(data_path: str, hog_config: str) -> None:
    ...
    
def main():
    
    config_path = Path(__file__).resolve().parents[2] / "config.yml"
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    wavelet_config = config["wavelet_config"]
    wavelet_config_db4 = wavelet_config["config_1"]
    wavelet_config_haar = wavelet_config["config_2"]
    raw_data_path = config["data"]["raw_data_path"]
    
    
    for folder in os.listdir(raw_data_path):
        for music_type_folder in os.listdir(os.path.join(raw_data_path, folder)):
            for file in os.listdir(os.path.join(raw_data_path, folder, music_type_folder)):
                ...
                
if __name__ == "__main__":
    main()