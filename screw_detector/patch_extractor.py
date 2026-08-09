"""
Módulo de recorte de patch (ROI) e normalização para 32x32 pixels.
"""

from typing import Tuple
import cv2
import numpy as np

from .config import DetectorConfig


class PatchExtractor:
    """
    Extrai e normaliza recortes (patches) quadrados em torno do centro do candidato,
    com suporte a padding refletido (BORDER_REFLECT_101) para regiões nas bordas da imagem.
    """

    def __init__(self, config: DetectorConfig):
        self.config = config

    def extract_patch(
        self,
        image: np.ndarray,
        cx: float,
        cy: float,
        radius: float
    ) -> np.ndarray:
        """
        Extrai um patch 32x32 normalizado em [0.0, 1.0] (float32).
        
        Args:
            image: Imagem de entrada (escala de cinza 2D ou BGR 3D).
            cx: Coordenada X do centro.
            cy: Coordenada Y do centro.
            radius: Raio estimado do candidato em pixels.
            
        Returns:
            np.ndarray: Array numpy 32x32 float32 normalizado em [0.0, 1.0].
        """
        # Se for imagem 3D, converte para cinza para o patch da rede
        if len(image.shape) == 3:
            gray_src = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_src = image

        h, w = gray_src.shape
        
        # Tamanho da janela quadrada a ser recortada
        margin_factor = self.config.patch_crop_margin_factor
        crop_size = max(16, int(round(margin_factor * radius)))
        
        half_size = crop_size // 2
        x1 = int(round(cx)) - half_size
        y1 = int(round(cy)) - half_size
        x2 = x1 + crop_size
        y2 = y1 + crop_size

        # Tratamento de bordas com padding refletido
        pad_top = max(0, -y1)
        pad_bottom = max(0, y2 - h)
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - w)

        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            padded_img = cv2.copyMakeBorder(
                gray_src,
                top=pad_top,
                bottom=pad_bottom,
                left=pad_left,
                right=pad_right,
                borderType=cv2.BORDER_REFLECT_101
            )
            # Ajusta coordenadas para a imagem com padding
            y1_adj = y1 + pad_top
            y2_adj = y2 + pad_top
            x1_adj = x1 + pad_left
            x2_adj = x2 + pad_left
            crop = padded_img[y1_adj:y2_adj, x1_adj:x2_adj]
        else:
            crop = gray_src[y1:y2, x1:x2]

        if crop.size == 0:
            # Fallback seguro
            crop = np.zeros((crop_size, crop_size), dtype=np.uint8)

        # Redimensionamento para o tamanho fixo (32, 32)
        target_w, target_h = self.config.patch_size
        if crop.shape[0] >= target_h and crop.shape[1] >= target_w:
            interpolation = cv2.INTER_AREA
        else:
            interpolation = cv2.INTER_CUBIC

        resized = cv2.resize(crop, (target_w, target_h), interpolation=interpolation)

        # Normalização float32 em [0.0, 1.0]
        normalized_patch = resized.astype(np.float32) / 255.0
        normalized_patch = np.clip(normalized_patch, 0.0, 1.0)

        return normalized_patch
