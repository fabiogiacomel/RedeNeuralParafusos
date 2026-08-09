import math
from typing import List, Tuple, Union, Optional
import cv2
import numpy as np

from .config import DetectorConfig
from .geometry import RawCandidate
from .preprocessor import PreprocessedImage


class FeatureExtractor:
    """
    Calcula as características geométricas para cada candidato:
    1. circularity
    2. radius
    3. radial_symmetry_score
    4. mean_edge_gradient
    5. internal_contrast
    6. combined_math_score
    """

    def __init__(self, config: DetectorConfig):
        self.config = config

    def extract_radial_profiles(
        self,
        gray: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
        num_samples: int = 16
    ) -> np.ndarray:
        """
        Amostra perfis de intensidade radial em 8 direções (0, 45, 90, 135, 180, 225, 270, 315 graus).
        
        Returns:
            np.ndarray: matriz shape (8, num_samples) com os valores de intensidade [0, 255].
        """
        angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
        h, w = gray.shape
        profiles = np.zeros((len(angles_deg), num_samples), dtype=np.float32)

        # Amostra ao longo do raio de 0 até radius
        r_steps = np.linspace(0.0, radius, num_samples, endpoint=True)

        for i, angle_deg in enumerate(angles_deg):
            rad = math.radians(angle_deg)
            cos_a = math.cos(rad)
            sin_a = math.sin(rad)

            for j, rho in enumerate(r_steps):
                px = int(round(cx + rho * cos_a))
                py = int(round(cy + rho * sin_a))

                # Safe clamp na borda
                px = max(0, min(w - 1, px))
                py = max(0, min(h - 1, py))
                profiles[i, j] = float(gray[py, px])

        return profiles

    def compute_radial_symmetry(
        self,
        gray: np.ndarray,
        cx: float,
        cy: float,
        radius: float
    ) -> float:
        """
        Calcula o nível de simetria radial nos 4 eixos (0-180°, 45-225°, 90-270°, 135-315°).
        Mede a coerência das intensidades opostas e a regularidade radial.
        
        Returns:
            float: Score de simetria normalizado em [0.0, 1.0].
        """
        num_samples = max(8, int(radius))
        profiles = self.extract_radial_profiles(gray, cx, cy, radius, num_samples=num_samples)

        # 4 pares de direções opostas (eixos):
        # 0: 0° e 180° (índices 0 e 4)
        # 1: 45° e 225° (índices 1 e 5)
        # 2: 90° e 270° (índices 2 e 6)
        # 3: 135° e 315° (índices 3 e 7)
        axis_pairs = [(0, 4), (1, 5), (2, 6), (3, 7)]
        axis_symmetries = []

        for idx_pos, idx_neg in axis_pairs:
            p_pos = profiles[idx_pos]
            p_neg = profiles[idx_neg]
            
            # Diferença média normalizada entre direções opostas
            mean_abs_diff = float(np.mean(np.abs(p_pos - p_neg)))
            axis_sym = max(0.0, 1.0 - (mean_abs_diff / 255.0))
            axis_symmetries.append(axis_sym)

        # Consistência global entre os eixos (desvio padrão baixo entre eixos = alta simetria)
        mean_axis_sym = float(np.mean(axis_symmetries))
        axis_std = float(np.std(axis_symmetries))
        
        # Penaliza assimetrias desbalanceadas
        symmetry_score = max(0.0, min(1.0, mean_axis_sym - (0.5 * axis_std)))
        return float(symmetry_score)

    def compute_edge_gradient(
        self,
        grad_magnitude: np.ndarray,
        cx: float,
        cy: float,
        radius: float
    ) -> float:
        """
        Calcula a magnitude média do gradiente na borda externa do parafuso (anel r ± delta).
        """
        h, w = grad_magnitude.shape
        num_angles = 36
        angles = np.linspace(0, 2 * math.pi, num_angles, endpoint=False)
        
        # Amostra na coroa circular externa: 0.9r, 1.0r e 1.1r
        radii_offsets = [0.90 * radius, 1.0 * radius, 1.10 * radius]
        gradients = []

        for r_curr in radii_offsets:
            for theta in angles:
                px = int(round(cx + r_curr * math.cos(theta)))
                py = int(round(cy + r_curr * math.sin(theta)))
                
                if 0 <= px < w and 0 <= py < h:
                    gradients.append(float(grad_magnitude[py, px]))

        if not gradients:
            return 0.0
        return float(np.mean(gradients))

    def compute_internal_contrast(
        self,
        gray: np.ndarray,
        cx: float,
        cy: float,
        radius: float
    ) -> float:
        """
        Calcula a diferença entre a intensidade luminosa média do centro da cabeça
        (disco interno 0 <= rho <= 0.45r) e da borda circular externa (anel 0.75r <= rho <= 1.15r).
        """
        h, w = gray.shape
        r_int = max(1, int(0.35 * radius))
        r_out_inner = max(r_int + 1, int(0.60 * radius))
        r_out_outer = max(r_out_inner + 1, int(0.95 * radius))

        # Criação de máscaras locais para cálculo rápido
        margin = int(1.2 * radius) + 2
        x1 = max(0, int(cx - margin))
        y1 = max(0, int(cy - margin))
        x2 = min(w, int(cx + margin + 1))
        y2 = min(h, int(cy + margin + 1))

        if x2 <= x1 or y2 <= y1:
            return 0.0

        roi_gray = gray[y1:y2, x1:x2]
        rh, rw = roi_gray.shape

        # Grade de coordenadas relativa ao centro
        center_rel_x = cx - x1
        center_rel_y = cy - y1
        yy, xx = np.ogrid[:rh, :rw]
        dist_from_center = np.sqrt((xx - center_rel_x)**2 + (yy - center_rel_y)**2)

        # Máscara do centro (ranhura) e da face da cabeça
        mask_center = dist_from_center <= r_int
        mask_outer = (dist_from_center >= r_out_inner) & (dist_from_center <= r_out_outer)

        if not np.any(mask_center) or not np.any(mask_outer):
            return 0.0

        mean_center = float(np.mean(roi_gray[mask_center]))
        mean_outer = float(np.mean(roi_gray[mask_outer]))

        contrast = abs(mean_outer - mean_center)
        return float(contrast)

    def calculate_features(
        self,
        prep: PreprocessedImage,
        cand: RawCandidate
    ) -> Tuple[List[float], float]:
        """
        Extrai o vetor de características e o combined_math_score para um candidato.
        
        Returns:
            Tuple[feature_vector, combined_math_score]:
            feature_vector = [circularity, radius, radial_symmetry_score, mean_edge_gradient, internal_contrast]
        """
        cx, cy, r = cand.x, cand.y, cand.radius

        # 1. Circularidade
        circularity = float(cand.initial_circularity)

        # 2. Raio
        radius = float(r)

        # 3. Simetria Radial
        radial_sym = self.compute_radial_symmetry(prep.gray, cx, cy, r)

        # 4. Gradiente Médio na Borda
        mean_edge_grad = self.compute_edge_gradient(prep.grad_magnitude, cx, cy, r)

        # 5. Contraste Interno
        internal_contrast = self.compute_internal_contrast(prep.gray, cx, cy, r)

        # Vetor de características bruto
        feature_vector = [
            circularity,
            radius,
            radial_sym,
            mean_edge_grad,
            internal_contrast
        ]

        # Normalizações para o score ponderado
        norm_circ = max(0.0, min(1.0, circularity))
        norm_sym = max(0.0, min(1.0, radial_sym))
        norm_grad = max(0.0, min(1.0, mean_edge_grad / 100.0))
        norm_cont = max(0.0, min(1.0, internal_contrast / 80.0))

        # Pontuação combinada ponderada
        cfg = self.config
        combined_score = (
            cfg.weight_circularity * norm_circ +
            cfg.weight_radial_symmetry * norm_sym +
            cfg.weight_edge_gradient * norm_grad +
            cfg.weight_internal_contrast * norm_cont
        )
        combined_score = max(0.0, min(1.0, float(combined_score)))

        return feature_vector, combined_score


def normalize_feature_vector(feature_vector: Union[List[float], np.ndarray]) -> np.ndarray:
    """
    Normaliza o vetor de características heterogêneo de 5 dimensões para escala balanceada [0, 1] / z-score
    compatível com a entrada da camada MLP (ScrewClassifierNet).
    
    Vetor bruto: [circularity, radius, radial_symmetry, mean_edge_gradient, internal_contrast]
    
    Retorna:
        np.ndarray: Array float32 shape (5,) devidamente escalado.
    """
    vec = np.asarray(feature_vector, dtype=np.float32)
    if vec.ndim == 1:
        circ = np.clip(vec[0], 0.0, 1.0)
        radius_scaled = np.clip(vec[1] / 50.0, 0.0, 2.0)
        sym = np.clip(vec[2], 0.0, 1.0)
        grad_scaled = np.clip(vec[3] / 150.0, 0.0, 2.0)
        cont_scaled = np.clip(vec[4] / 100.0, 0.0, 2.0)
        return np.array([circ, radius_scaled, sym, grad_scaled, cont_scaled], dtype=np.float32)
    elif vec.ndim == 2:
        # Batch de features (B, 5)
        out = np.zeros_like(vec, dtype=np.float32)
        out[:, 0] = np.clip(vec[:, 0], 0.0, 1.0)
        out[:, 1] = np.clip(vec[:, 1] / 50.0, 0.0, 2.0)
        out[:, 2] = np.clip(vec[:, 2], 0.0, 1.0)
        out[:, 3] = np.clip(vec[:, 3] / 150.0, 0.0, 2.0)
        out[:, 4] = np.clip(vec[:, 4] / 100.0, 0.0, 2.0)
        return out
    raise ValueError(f"Formato inesperado para vetor de características: {vec.shape}")

