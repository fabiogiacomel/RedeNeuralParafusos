"""
Configurações e hiperparâmetros para o Detector Matemático de Candidatos a Parafusos.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class DetectorConfig:
    """Configurações da Camada 1: Filtro Geométrico Matemático."""

    # --- Dimensões e escala de busca de raios (pixels) ---
    min_radius: int = 5
    max_radius: int = 80

    # Relação de escala opcional baseada na resolução da imagem (menor dimensão)
    use_resolution_scaling: bool = False
    min_radius_ratio: float = 0.005  # ex: 0.5% da menor dimensão
    max_radius_ratio: float = 0.08   # ex: 8.0% da menor dimensão

    # --- Pré-processamento ---
    gaussian_kernel_size: Tuple[int, int] = (5, 5)
    gaussian_sigma: float = 1.2
    sobel_kernel_size: int = 3

    # --- Transformada de Hough para Círculos (cv2.HoughCircles) ---
    hough_enabled: bool = True
    hough_dp: float = 1.2
    hough_min_dist_factor: float = 1.5  # minDist = factor * min_radius
    hough_param1: float = 100.0         # Limiar superior do detector de borda Canny
    hough_param2: float = 26.0          # Limiar do acumulador para centros de círculos

    # --- Análise de Contornos e Circularidade ---
    contours_enabled: bool = True
    circularity_threshold: float = 0.65  # Limiar mínimo de circularidade C = 4*pi*A / P^2
    contour_min_area: float = 25.0       # Área mínima em pixels para análise de contorno
    adaptive_thresh_block_size: int = 15
    adaptive_thresh_c: float = 3.0

    # --- Fusão e Supressão Não-Máxima (NMS) ---
    nms_overlap_threshold: float = 0.45  # IoU circular ou sobreposição de centros
    nms_center_dist_ratio: float = 0.6   # Distância entre centros < ratio * min(r1, r2)

    # --- Extração de Patches ---
    patch_size: Tuple[int, int] = (32, 32)
    patch_crop_margin_factor: float = 2.4  # Largura da ROI = 2.4 * r

    # --- Pesos para o Combined Math Score ---
    # Score = w_circ * C + w_sym * S_rad + w_grad * G_norm + w_cont * C_int_norm
    weight_circularity: float = 0.25
    weight_radial_symmetry: float = 0.35
    weight_edge_gradient: float = 0.20
    weight_internal_contrast: float = 0.20

    # Limiar mínimo de corte para retornar o candidato
    min_combined_score: float = 0.35

    def compute_radius_bounds(self, height: int, width: int) -> Tuple[int, int]:
        """Calcula os limites inferior e superior de raio baseando-se na resolução se habilitado."""
        if not self.use_resolution_scaling:
            return self.min_radius, self.max_radius

        min_dim = min(height, width)
        calculated_min = max(4, int(min_dim * self.min_radius_ratio))
        calculated_max = max(calculated_min + 5, int(min_dim * self.max_radius_ratio))
        return calculated_min, calculated_max
