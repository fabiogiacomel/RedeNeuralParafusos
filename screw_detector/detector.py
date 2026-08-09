"""
Pipeline principal de detecção matemática de candidatos a parafusos.
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np

from .config import DetectorConfig
from .models import ScrewCandidate
from .preprocessor import ImagePreprocessor, PreprocessedImage
from .geometry import CircularGeometryFilter
from .features import FeatureExtractor
from .patch_extractor import PatchExtractor


class ScrewCandidateDetector:
    """
    Detector Matemático de Candidatos a Parafusos (Camada 1).
    Orquestra o pré-processamento, a geometria circular, a extração de métricas
    e o recorte de patches normalizados.
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.preprocessor = ImagePreprocessor(self.config)
        self.geometry_filter = CircularGeometryFilter(self.config)
        self.feature_extractor = FeatureExtractor(self.config)
        self.patch_extractor = PatchExtractor(self.config)

    def detect(self, image_input: Union[str, Path, np.ndarray]) -> List[ScrewCandidate]:
        """
        Executa a detecção completa na imagem fornecida.
        
        Args:
            image_input: Caminho para a imagem (str / Path) ou imagem em memória (np.ndarray).
            
        Returns:
            List[ScrewCandidate]: Lista de candidatos detectados ordenados por combined_math_score decrescente.
        """
        # 1. Pré-processamento e gradientes
        prep = self.preprocessor.preprocess(image_input)

        # 2. Extração geométrica circular (Hough + Contornos + NMS)
        raw_candidates = self.geometry_filter.extract_candidates(prep)

        # 3. Extração do vetor de características e filtragem por pontuação
        scored_candidates = []
        for raw_cand in raw_candidates:
            feat_vec, score = self.feature_extractor.calculate_features(prep, raw_cand)

            if score >= self.config.min_combined_score:
                patch = self.patch_extractor.extract_patch(
                    prep.gray,
                    raw_cand.x,
                    raw_cand.y,
                    raw_cand.radius
                )
                scored_candidates.append({
                    "raw": raw_cand,
                    "score": score,
                    "features": feat_vec,
                    "patch": patch
                })

        # 4. Ordenação decrescente por score de confiança matemática
        scored_candidates.sort(key=lambda item: item["score"], reverse=True)

        # 5. Construção dos objetos ScrewCandidate com IDs sequenciais
        candidates: List[ScrewCandidate] = []
        for idx, item in enumerate(scored_candidates, start=1):
            raw = item["raw"]
            candidates.append(
                ScrewCandidate(
                    candidate_id=idx,
                    center={"x": int(round(raw.x)), "y": int(round(raw.y))},
                    radius=round(float(raw.radius), 2),
                    combined_math_score=round(float(item["score"]), 4),
                    feature_vector=[round(float(v), 4) for v in item["features"]],
                    patch_32x32=item["patch"]
                )
            )

        return candidates


def detect_candidates(
    image_input: Union[str, Path, np.ndarray],
    config: Optional[DetectorConfig] = None
) -> List[ScrewCandidate]:
    """
    Função de alto nível para detecção de candidatos a parafusos.
    
    Args:
        image_input: Caminho para a imagem ou array numpy.
        config: Configurações opcionais da detecção.
        
    Returns:
        List[ScrewCandidate]: Lista de candidatos detectados.
    """
    detector = ScrewCandidateDetector(config=config)
    return detector.detect(image_input)
