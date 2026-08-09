"""
Integração da Camada 1 (Filtro Geométrico) com a Camada 2 (Classificador Híbrido).
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import torch

from .config import DetectorConfig
from .detector import ScrewCandidateDetector, detect_candidates
from .dataset_generator import CLASS_NAMES, IDX_TO_CLASS
from .features import normalize_feature_vector
from .models import ScrewCandidate
from .models_nn import ScrewPoseAndClassNet, create_model
from .pose_estimator import vector_to_angle_deg, canonicalize_angle, estimate_screw_dimensions


class ScrewClassifierInference:
    """
    Motor de inferência multi-tarefa para classificação e estimação de pose 2D dos candidatos.
    Implementa:
    - Classificação em 5 classes com política de incerteza (< 0.60).
    - Regressão de orientação angular contínua com canonicalização de simetria.
    - Refinamento do centro físico em precisão sub-pixel.
    - Estimação de diâmetro externo e tamanho da ranhura de encaixe.
    """

    def __init__(
        self,
        weights_path: str = "weights/best_screw_pose_classifier.pth",
        uncertainty_threshold: float = 0.60,
        device: Optional[str] = None
    ):
        self.uncertainty_threshold = uncertainty_threshold
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        
        self.model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(self.device)
        
        # Fallback de caminhos se especificado o da fase 2 ou 3
        if not os.path.exists(weights_path) and os.path.exists("weights/best_screw_classifier.pth"):
            weights_path = "weights/best_screw_classifier.pth"

        if os.path.exists(weights_path):
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
        else:
            raise FileNotFoundError(f"Arquivo de pesos não encontrado em: {weights_path}.")

    def classify_candidates(self, candidates: List[ScrewCandidate]) -> List[ScrewCandidate]:
        """
        Classifica e estima a pose 2D de uma lista de candidatos em lote (batch inference).
        Preenche `predicted_class`, `confidence`, `rotation_deg`, `subpixel_center`, `outer_diameter_px` e `inner_drive_size_px`.
        """
        if not candidates:
            return []

        patches_list = []
        features_list = []

        for cand in candidates:
            patch_norm = cand.patch_32x32.astype(np.float32)
            feat_norm = normalize_feature_vector(cand.feature_vector)
            patches_list.append(patch_norm)
            features_list.append(feat_norm)

        patches_arr = np.array(patches_list, dtype=np.float32)
        features_arr = np.array(features_list, dtype=np.float32)

        patches_tensor = torch.tensor(patches_arr, dtype=torch.float32).unsqueeze(1).to(self.device)
        features_tensor = torch.tensor(features_arr, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            out = self.model(patches_tensor, features_tensor)
            if isinstance(out, tuple):
                logits, pred_poses = out
                poses_np = pred_poses.cpu().numpy()
            else:
                logits = out
                poses_np = None
            
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        for idx, cand in enumerate(candidates):
            cand_probs = probs[idx]
            top_idx = int(np.argmax(cand_probs))
            top_conf = float(cand_probs[top_idx])

            # Incerteza
            if top_conf < self.uncertainty_threshold:
                cand.predicted_class = "uncertain"
                cand.confidence = round(top_conf, 4)
                cand.rotation_deg = 0.0
                cand.subpixel_center = (float(cand.center["x"]), float(cand.center["y"]))
                cand.outer_diameter_px = round(2.0 * cand.radius, 2)
                cand.inner_drive_size_px = 0.0
            else:
                cls_name = IDX_TO_CLASS[top_idx]
                cand.predicted_class = cls_name
                cand.confidence = round(top_conf, 4)

                if poses_np is not None and cls_name != "non_screw":
                    sin_val, cos_val, dx_sub, dy_sub = poses_np[idx]
                    
                    # 1. Rotação em graus e canonicalização por simetria
                    raw_deg = vector_to_angle_deg(sin_val, cos_val)
                    cand.rotation_deg = round(canonicalize_angle(raw_deg, cls_name), 2)

                    # 2. Centro sub-pixel físico
                    # Clamp de segurança no deslocamento sub-pixel (-2.5px a +2.5px)
                    dx_clamped = float(np.clip(dx_sub, -2.5, 2.5))
                    dy_clamped = float(np.clip(dy_sub, -2.5, 2.5))
                    sub_x = float(cand.center["x"]) + dx_clamped
                    sub_y = float(cand.center["y"]) + dy_clamped
                    cand.subpixel_center = (round(sub_x, 3), round(sub_y, 3))

                    # 3. Dimensões estimadas
                    d_out, d_in = estimate_screw_dimensions(cand.radius, cls_name)
                    cand.outer_diameter_px = d_out
                    cand.inner_drive_size_px = d_in
                else:
                    cand.rotation_deg = 0.0
                    cand.subpixel_center = (float(cand.center["x"]), float(cand.center["y"]))
                    cand.outer_diameter_px = round(2.0 * cand.radius, 2)
                    cand.inner_drive_size_px = 0.0

        return candidates


def detect_and_classify_screws(
    image_input: Union[str, Path, np.ndarray],
    detector_config: Optional[DetectorConfig] = None,
    weights_path: str = "weights/best_screw_pose_classifier.pth",
    uncertainty_threshold: float = 0.60
) -> List[ScrewCandidate]:
    """
    Pipeline completa ponta a ponta (Camada 1 + Camada 2 + Camada 3):
    1. Detecção e filtragem geométrica
    2. Classificação multi-tarefa em 5 classes
    3. Estimação de pose 2D (rotação e centro sub-pixel) e dimensões.
    """
    candidates = detect_candidates(image_input, config=detector_config)

    # Fallback de caminho
    if not os.path.exists(weights_path) and os.path.exists("weights/best_screw_classifier.pth"):
        weights_path = "weights/best_screw_classifier.pth"

    if os.path.exists(weights_path) and candidates:
        classifier = ScrewClassifierInference(
            weights_path=weights_path,
            uncertainty_threshold=uncertainty_threshold
        )
        candidates = classifier.classify_candidates(candidates)

    return candidates


# Alias
detect_and_estimate_screw_pose = detect_and_classify_screws

