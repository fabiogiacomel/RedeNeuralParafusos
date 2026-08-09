"""
Módulo de geometria circular: Transformada de Hough, Análise de Contornos, Circularidade e NMS.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple
import cv2
import numpy as np

from .config import DetectorConfig
from .preprocessor import PreprocessedImage


@dataclass
class RawCandidate:
    """Candidato geométrico bruto antes do ranqueamento completo."""
    x: float
    y: float
    radius: float
    source: str                    # 'hough', 'contour', 'merged'
    initial_circularity: float = 1.0


class CircularGeometryFilter:
    """
    Combina a Transformada de Hough para Círculos com a Análise de Contornos Fechados
    e aplica Supressão Não-Máxima (NMS) geométrica.
    """

    def __init__(self, config: DetectorConfig):
        self.config = config

    def detect_hough_circles(self, prep: PreprocessedImage, min_r: int, max_r: int) -> List[RawCandidate]:
        """Detecta círculos utilizando a Transformada de Hough."""
        if not self.config.hough_enabled:
            return []

        min_dist = max(10, int(min_r * self.config.hough_min_dist_factor))
        
        circles = cv2.HoughCircles(
            prep.blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.config.hough_dp,
            minDist=min_dist,
            param1=self.config.hough_param1,
            param2=self.config.hough_param2,
            minRadius=min_r,
            maxRadius=max_r
        )

        candidates = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            h, w = prep.gray.shape
            for (x, y, r) in circles:
                # Filtrar centros que estejam fora dos limites da imagem
                if 0 <= x < w and 0 <= y < h and min_r <= r <= max_r:
                    candidates.append(RawCandidate(
                        x=float(x),
                        y=float(y),
                        radius=float(r),
                        source="hough",
                        initial_circularity=0.90  # Confiança inicial estimada
                    ))
        return candidates

    def detect_contour_circles(self, prep: PreprocessedImage, min_r: int, max_r: int) -> List[RawCandidate]:
        """
        Detecta regiões circulares através de binarização adaptativa e fator de forma circular C = 4*pi*A / P^2.
        """
        if not self.config.contours_enabled:
            return []

        h, w = prep.gray.shape
        candidates = []

        # 1. Binarização adaptativa
        block_size = self.config.adaptive_thresh_block_size
        if block_size % 2 == 0:
            block_size += 1
        
        thresh1 = cv2.adaptiveThreshold(
            prep.blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            self.config.adaptive_thresh_c
        )

        # 2. Fechamento morfológico para conectar contornos
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel, iterations=1)

        # 3. Busca de contornos
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.config.contour_min_area:
                continue

            perimeter = cv2.arcLength(cnt, closed=True)
            if perimeter <= 0:
                continue

            # Fator de circularidade C = 4 * pi * A / (P^2)
            circularity = (4.0 * math.pi * area) / (perimeter ** 2)

            if circularity >= self.config.circularity_threshold:
                (cx, cy), radius = cv2.minEnclosingCircle(cnt)

                if min_r <= radius <= max_r and 0 <= cx < w and 0 <= cy < h:
                    candidates.append(RawCandidate(
                        x=float(cx),
                        y=float(cy),
                        radius=float(radius),
                        source="contour",
                        initial_circularity=float(min(1.0, circularity))
                    ))

        return candidates

    @staticmethod
    def _circle_iou(c1: RawCandidate, c2: RawCandidate) -> float:
        """Calcula o IoU (Interseção sobre União) aproximado entre dois círculos."""
        d = math.hypot(c1.x - c2.x, c1.y - c2.y)
        r1, r2 = c1.radius, c2.radius

        # Círculos completamente separados
        if d >= r1 + r2:
            return 0.0

        # Um círculo contido dentro do outro
        if d <= abs(r1 - r2):
            smaller_area = math.pi * (min(r1, r2) ** 2)
            larger_area = math.pi * (max(r1, r2) ** 2)
            return smaller_area / larger_area

        # Interseção parcial
        alpha = math.acos((r1**2 + d**2 - r2**2) / (2 * r1 * d))
        beta = math.acos((r2**2 + d**2 - r1**2) / (2 * r2 * d))
        
        area_inter = (r1**2 * alpha - 0.5 * r1**2 * math.sin(2 * alpha) +
                      r2**2 * beta - 0.5 * r2**2 * math.sin(2 * beta))
        
        area_union = (math.pi * r1**2) + (math.pi * r2**2) - area_inter
        return area_inter / max(1e-6, area_union)

    def apply_nms(self, candidates: List[RawCandidate]) -> List[RawCandidate]:
        """
        Aplica Supressão Não-Máxima para fundir detecções duplicadas de Hough e Contornos.
        """
        if not candidates:
            return []

        # Ordena candidatos pela circularidade inicial decrescente
        sorted_candidates = sorted(candidates, key=lambda c: c.initial_circularity, reverse=True)
        kept: List[RawCandidate] = []

        for cand in sorted_candidates:
            should_merge = False
            for idx, existing in enumerate(kept):
                dist = math.hypot(cand.x - existing.x, cand.y - existing.y)
                min_r = min(cand.radius, existing.radius)
                
                # Critério 1: Distância entre centros muito próxima
                close_centers = dist < (self.config.nms_center_dist_ratio * min_r)
                
                # Critério 2: IoU elevado
                high_iou = self._circle_iou(cand, existing) > self.config.nms_overlap_threshold

                if close_centers or high_iou:
                    # Funde calculando média ponderada
                    new_x = (existing.x + cand.x) / 2.0
                    new_y = (existing.y + cand.y) / 2.0
                    new_r = (existing.radius + cand.radius) / 2.0
                    new_circ = max(existing.initial_circularity, cand.initial_circularity)
                    kept[idx] = RawCandidate(
                        x=new_x,
                        y=new_y,
                        radius=new_r,
                        source="merged",
                        initial_circularity=new_circ
                    )
                    should_merge = True
                    break

            if not should_merge:
                kept.append(cand)

        return kept

    def extract_candidates(self, prep: PreprocessedImage) -> List[RawCandidate]:
        """
        Pipeline geométrica completa: Hough + Contornos + NMS.
        """
        h, w = prep.gray.shape
        min_r, max_r = self.config.compute_radius_bounds(h, w)

        hough_cands = self.detect_hough_circles(prep, min_r, max_r)
        contour_cands = self.detect_contour_circles(prep, min_r, max_r)

        all_cands = hough_cands + contour_cands
        filtered_cands = self.apply_nms(all_cands)
        return filtered_cands
