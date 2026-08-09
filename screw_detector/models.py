from dataclasses import dataclass, asdict
import json
from typing import Dict, List, Any, Optional, Tuple
import numpy as np


@dataclass
class ScrewCandidate:
    """
    Representação estruturada de um candidato a parafuso detectado pela Camada 1,
    classificado pela Camada 2 e com pose 2D refinada pela Camada 3.
    """
    candidate_id: int
    center: Dict[str, int]               # {"x": int, "y": int}
    radius: float                        # Raio estimado em pixels
    combined_math_score: float           # Média ponderada calibrada das características [0.0, 1.0]
    feature_vector: List[float]          # [circularity, radius, symmetry, gradient, contrast]
    patch_32x32: np.ndarray              # Array numpy 32x32 normalizado em [0.0, 1.0] (float32)
    predicted_class: Optional[str] = None # 'phillips', 'torx', 'fenda', 'allen', 'non_screw', 'uncertain'
    confidence: Optional[float] = None    # Confiança da classificação da rede neural [0.0, 1.0]
    rotation_deg: float = 0.0             # Ângulo de rotação da ranhura em graus (-180° a 180° ou canonical)
    subpixel_center: Tuple[float, float] = (0.0, 0.0) # Centro físico (x, y) com precisão sub-pixel
    outer_diameter_px: float = 0.0        # Diâmetro externo da cabeça em pixels
    inner_drive_size_px: float = 0.0      # Tamanho estimado do encaixe da chave em pixels

    def to_dict(self, include_patch: bool = False) -> Dict[str, Any]:
        """
        Converte o candidato em um dicionário serializável.
        
        Args:
            include_patch: Se True, converte o patch_32x32 para lista de listas (JSON compatible).
        """
        data = {
            "candidate_id": self.candidate_id,
            "center": {"x": int(self.center["x"]), "y": int(self.center["y"])},
            "subpixel_center": {"x": round(float(self.subpixel_center[0]), 3), "y": round(float(self.subpixel_center[1]), 3)},
            "radius": round(float(self.radius), 2),
            "outer_diameter_px": round(float(self.outer_diameter_px), 2),
            "inner_drive_size_px": round(float(self.inner_drive_size_px), 2),
            "rotation_deg": round(float(self.rotation_deg), 2),
            "combined_math_score": round(float(self.combined_math_score), 4),
            "feature_vector": [round(float(v), 4) for v in self.feature_vector],
        }
        if self.predicted_class is not None:
            data["predicted_class"] = self.predicted_class
        if self.confidence is not None:
            data["confidence"] = round(float(self.confidence), 4)

        if include_patch:
            data["patch_32x32"] = self.patch_32x32.tolist()
        return data

    def to_json(self, include_patch: bool = False, indent: int = 2) -> str:
        """Serializa os dados do candidato para string JSON formatada."""
        return json.dumps(self.to_dict(include_patch=include_patch), indent=indent)

    def __repr__(self) -> str:
        cls_info = f", class={self.predicted_class} ({self.confidence:.2f})" if self.predicted_class else ""
        pose_info = f", rot={self.rotation_deg:.1f}°, subpx=({self.subpixel_center[0]:.2f}, {self.subpixel_center[1]:.2f})"
        return (
            f"ScrewCandidate(id={self.candidate_id}, "
            f"center=({self.center['x']}, {self.center['y']}), "
            f"r={self.radius:.1f}"
            f"{cls_info}"
            f"{pose_info}, "
            f"score={self.combined_math_score:.3f})"
        )
