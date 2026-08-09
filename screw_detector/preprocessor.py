"""
Módulo de pré-processamento de imagens e cálculo de gradientes diferenciais.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union
import cv2
import numpy as np

from .config import DetectorConfig


@dataclass
class PreprocessedImage:
    """Estrutura com os resultados do pré-processamento."""
    original_bgr: np.ndarray        # Imagem colorida original (BGR uint8)
    gray: np.ndarray                # Imagem em escala de cinza (uint8)
    blurred: np.ndarray             # Imagem suavizada (uint8)
    grad_x: np.ndarray              # Gradiente horizontal Sobel (float32)
    grad_y: np.ndarray              # Gradiente vertical Sobel (float32)
    grad_magnitude: np.ndarray      # Magnitude do gradiente sqrt(Gx^2 + Gy^2) (float32)
    grad_angle: np.ndarray          # Ângulo do gradiente em radianos (float32)


class ImagePreprocessor:
    """
    Executa a conversão para escala de cinza, redução de ruído gaussiano
    e o cálculo dos operadores diferenciais de Sobel.
    """

    def __init__(self, config: DetectorConfig):
        self.config = config

    def load_image(self, image_input: Union[str, Path, np.ndarray]) -> np.ndarray:
        """
        Carrega ou valida a imagem de entrada.
        
        Args:
            image_input: Caminho para o arquivo ou numpy array (BGR ou Grayscale).
            
        Returns:
            np.ndarray: Imagem em formato BGR (H, W, 3) uint8.
        """
        if isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            img = cv2.imread(path_str, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Não foi possível carregar a imagem em: {path_str}")
            return img

        if isinstance(image_input, np.ndarray):
            if image_input.size == 0:
                raise ValueError("Array de imagem de entrada está vazio.")
            
            if image_input.dtype != np.uint8:
                # Normalização/conversão se fornecido em float [0, 1] ou [0, 255]
                if np.issubdtype(image_input.dtype, np.floating):
                    if image_input.max() <= 1.0:
                        image_input = (image_input * 255.0).clip(0, 255).astype(np.uint8)
                    else:
                        image_input = image_input.clip(0, 255).astype(np.uint8)

            if len(image_input.shape) == 2:
                # Converte escala de cinza para BGR de 3 canais
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            elif len(image_input.shape) == 3:
                if image_input.shape[2] == 4:
                    return cv2.cvtColor(image_input, cv2.COLOR_BGRA2BGR)
                elif image_input.shape[2] == 3:
                    return image_input.copy()
            raise ValueError(f"Dimensão de imagem incompatível: {image_input.shape}")

        raise TypeError(f"Tipo de entrada não suportado: {type(image_input)}")

    def preprocess(self, image_input: Union[str, Path, np.ndarray]) -> PreprocessedImage:
        """
        Executa a pipeline de pré-processamento na imagem fornecida.
        """
        bgr = self.load_image(image_input)

        # 1. Conversão para escala de cinza
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # 2. Suavização Gaussiana para redução de ruído de alta frequência
        ksize = self.config.gaussian_kernel_size
        sigma = self.config.gaussian_sigma
        blurred = cv2.GaussianBlur(gray, ksize, sigmaX=sigma, sigmaY=sigma)

        # 3. Cálculo dos gradientes de Sobel (Gx e Gy em float32)
        k_sobel = self.config.sobel_kernel_size
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=k_sobel)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=k_sobel)

        # 4. Magnitude do gradiente e orientação angular
        # magnitude = sqrt(Gx^2 + Gy^2)
        grad_magnitude = cv2.magnitude(grad_x, grad_y)
        grad_angle = np.arctan2(grad_y, grad_x)

        return PreprocessedImage(
            original_bgr=bgr,
            gray=gray,
            blurred=blurred,
            grad_x=grad_x,
            grad_y=grad_y,
            grad_magnitude=grad_magnitude,
            grad_angle=grad_angle,
        )
