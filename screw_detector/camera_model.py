"""
Módulo de Modelo de Câmera Pinhole, Retroprojeção 3D e Estimação do Vetor Normal de Superfície.
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np


@dataclass
class PinholeCameraModel:
    """
    Modelo de Câmera Pinhole com parâmetros intrínsecos calibrados (K).
    """
    fx: float = 600.0          # Distância focal em X (pixels)
    fy: float = 600.0          # Distância focal em Y (pixels)
    cx: float = 400.0          # Ponto principal X (pixels)
    cy: float = 300.0          # Ponto principal Y (pixels)
    width: int = 800           # Largura da imagem (pixels)
    height: int = 600          # Altura da imagem (pixels)

    @property
    def K(self) -> np.ndarray:
        """Retorna a matriz intrínseca 3x3 da câmera."""
        return np.array([
            [self.fx, 0.0,     self.cx],
            [0.0,     self.fy, self.cy],
            [0.0,     0.0,     1.0]
        ], dtype=np.float64)

    @property
    def f_mean(self) -> float:
        """Distância focal média (fx + fy) / 2."""
        return (self.fx + self.fy) / 2.0

    def back_project(self, x_subpixel: float, y_subpixel: float, depth_m: float) -> Tuple[float, float, float]:
        """
        Converte uma coordenada 2D sub-pixel (u, v) e profundidade Z (metros) no ponto 3D da câmera (X, Y, Z).
        
        Args:
            x_subpixel: Coordenada horizontal u.
            y_subpixel: Coordenada vertical v.
            depth_m: Profundidade Z em metros.
            
        Returns:
            Tuple[X, Y, Z]: Coordenadas 3D no referencial da câmera em metros.
        """
        if depth_m <= 0.0:
            raise ValueError(f"Profundidade deve ser positiva: {depth_m}m")

        X = ((float(x_subpixel) - self.cx) * float(depth_m)) / self.fx
        Y = ((float(y_subpixel) - self.cy) * float(depth_m)) / self.fy
        Z = float(depth_m)

        return round(X, 5), round(Y, 5), round(Z, 5)

    def project(self, X: float, Y: float, Z: float) -> Tuple[float, float]:
        """
        Projeta um ponto 3D (X, Y, Z) na imagem 2D (u, v).
        """
        if Z <= 0.0:
            raise ValueError(f"Ponto 3D atrás da câmera: Z={Z}")

        u = (X * self.fx / Z) + self.cx
        v = (Y * self.fy / Z) + self.cy
        return float(u), float(v)

    def estimate_surface_normal(
        self,
        depth_map: np.ndarray,
        center_px: Tuple[float, float],
        radius_px: float,
        roi_margin_ratio: float = 1.8
    ) -> Tuple[np.ndarray, float, float]:
        """
        Calcula o vetor normal local da superfície (nx, ny, nz) e os ângulos de atitude (Roll, Pitch)
        através de ajuste de plano por Mínimos Quadrados / SVD na vizinhança da ROI de profundidade.
        
        Args:
            depth_map: Matriz 2D de profundidade em metros (float32 / float64).
            center_px: Centro 2D (cx, cy) do candidato.
            radius_px: Raio estimado em pixels.
            roi_margin_ratio: Fator de abertura da vizinhança para o ajuste de plano.
            
        Returns:
            Tuple[normal_vector, roll_rad, pitch_rad]:
            normal_vector: np.ndarray shape (3,) normalizado apontando para a câmera.
            roll_rad: Inclinação Roll em radianos em torno do eixo X.
            pitch_rad: Inclinação Pitch em radianos em torno do eixo Y.
        """
        h, w = depth_map.shape
        cx, cy = center_px
        r = float(radius_px)

        # Delimita vizinhança local ao redor do parafuso (anel externo para pegar o plano da placa)
        margin = int(round(roi_margin_ratio * r))
        x1 = max(0, int(round(cx)) - margin)
        y1 = max(0, int(round(cy)) - margin)
        x2 = min(w, int(round(cx)) + margin + 1)
        y2 = min(h, int(round(cy)) + margin + 1)

        points_3d = []
        r_inner_sq = (0.75 * r) ** 2
        r_outer_sq = (roi_margin_ratio * r) ** 2

        for py in range(y1, y2, 2):  # Amostragem em grade com passo 2 para eficiência
            for px in range(x1, x2, 2):
                dist_sq = (px - cx)**2 + (py - cy)**2
                # Amostra na coroa circular ao redor da cabeça (plano da PCB de apoio)
                if r_inner_sq <= dist_sq <= r_outer_sq:
                    depth_z = float(depth_map[py, px])
                    if depth_z > 0.05 and not np.isnan(depth_z):
                        X_i, Y_i, Z_i = self.back_project(px, py, depth_z)
                        points_3d.append([X_i, Y_i, Z_i])

        if len(points_3d) < 6:
            # Fallback seguro caso não haja pontos suficientes: normal perpendicular (0, 0, 1)
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return normal, 0.0, 0.0

        points_arr = np.array(points_3d, dtype=np.float64)

        # Centralização dos pontos (subtrai baricentro)
        centroid = np.mean(points_arr, axis=0)
        centered = points_arr - centroid

        # SVD na matriz de dispersão 3x3
        # A normal do melhor plano ajustado é o autovetor do menor valor singular
        _, _, vh = np.linalg.svd(centered)
        normal = vh[-1]  # Última linha da matriz V transposta

        # Garante norma unitária
        normal_len = np.linalg.norm(normal)
        if normal_len > 1e-7:
            normal = normal / normal_len
        else:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Convenção: o vetor normal deve apontar na direção da câmera (nz > 0)
        if normal[2] < 0:
            normal = -normal

        # Cálculo dos ângulos de atitude espacial (Roll e Pitch)
        nx, ny, nz = normal[0], normal[1], normal[2]
        roll_rad = math.atan2(nx, nz)
        pitch_rad = math.atan2(-ny, math.sqrt(nx**2 + nz**2))

        return normal, float(roll_rad), float(pitch_rad)
