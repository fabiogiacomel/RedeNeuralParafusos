"""
Motor de Inferência ONNX Runtime com Aceleração por Hardware (TensorRT, CUDA e CPU Fallback).
"""

import os
from typing import List, Optional, Tuple, Union
import numpy as np

from .dataset_generator import CLASS_NAMES, IDX_TO_CLASS
from .features import normalize_feature_vector
from .models import ScrewCandidate
from .pose_estimator import vector_to_angle_deg, canonicalize_angle, estimate_screw_dimensions


class ONNXRuntimeInference:
    """
    Motor de inferência de alto desempenho via ONNX Runtime.
    Tenta carregar os provedores de execução na seguinte ordem de prioridade:
    1. TensorRTExecutionProvider (com suporte a FP16 e cache de engine)
    2. CUDAExecutionProvider
    3. CPUExecutionProvider (fallback padrão)
    """

    def __init__(
        self,
        onnx_model_path: str = "weights/screw_pose_classifier.onnx",
        uncertainty_threshold: float = 0.60,
        preferred_provider: Optional[str] = None
    ):
        self.onnx_model_path = onnx_model_path
        self.uncertainty_threshold = uncertainty_threshold
        self.session = None
        self.active_provider = "UNKNOWN"

        if not os.path.exists(onnx_model_path):
            raise FileNotFoundError(f"Modelo ONNX não encontrado em: '{onnx_model_path}'")

        self._init_session(preferred_provider)

    def _init_session(self, preferred_provider: Optional[str] = None):
        """Inicializa a sessão do ONNX Runtime com a cadeia de provedores configurada."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime não está instalado. Instale via 'pip install onnxruntime' ou 'onnxruntime-gpu'.")

        available_providers = ort.get_available_providers()

        # Configuração dos Provedores em ordem de prioridade
        trt_options = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "weights/trt_cache",
            "trt_max_workspace_size": 1 << 30  # 1GB
        }

        configured_providers = []
        if preferred_provider and preferred_provider in available_providers:
            if preferred_provider == "TensorRTExecutionProvider":
                configured_providers.append(("TensorRTExecutionProvider", trt_options))
            else:
                configured_providers.append(preferred_provider)

        # Adiciona a cadeia padrão se o preferred_provider não for exclusivo
        if "TensorRTExecutionProvider" in available_providers and ("TensorRTExecutionProvider", trt_options) not in configured_providers:
            configured_providers.append(("TensorRTExecutionProvider", trt_options))
        if "CUDAExecutionProvider" in available_providers and "CUDAExecutionProvider" not in configured_providers:
            configured_providers.append("CUDAExecutionProvider")
        if "CPUExecutionProvider" in available_providers and "CPUExecutionProvider" not in configured_providers:
            configured_providers.append("CPUExecutionProvider")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            self.onnx_model_path,
            sess_options=sess_options,
            providers=configured_providers
        )
        self.active_provider = self.session.get_providers()[0]
        print(f"[+] Sessão ONNX Runtime ativa -> Provedor: {self.active_provider}")

    def infer(self, patches: np.ndarray, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executa inferência direta nos tensores de entrada.
        
        Args:
            patches: np.ndarray shape (B, 1, 32, 32) float32 [0.0, 1.0].
            features: np.ndarray shape (B, 5) float32 normalizado.
            
        Returns:
            Tuple[logits, pose_4d]:
            logits: (B, 5)
            pose_4d: (B, 4) -> [sin, cos, dx, dy]
        """
        input_names = [inp.name for inp in self.session.get_inputs()]
        output_names = [out.name for out in self.session.get_outputs()]

        inputs = {
            input_names[0]: patches.astype(np.float32),
            input_names[1]: features.astype(np.float32)
        }

        outputs = self.session.run(output_names, inputs)
        logits = outputs[0]
        pose_4d = outputs[1] if len(outputs) > 1 else np.zeros((patches.shape[0], 4), dtype=np.float32)

        return logits, pose_4d

    def classify_and_estimate_pose(self, candidates: List[ScrewCandidate]) -> List[ScrewCandidate]:
        """
        Processa em lote uma lista de ScrewCandidate, preenchendo todos os atributos de classe e pose 2D.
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

        patches_arr = np.array(patches_list, dtype=np.float32)[:, np.newaxis, :, :]  # (B, 1, 32, 32)
        features_arr = np.array(features_list, dtype=np.float32)                    # (B, 5)

        logits, poses_np = self.infer(patches_arr, features_arr)

        # Softmax nas saídas
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        for idx, cand in enumerate(candidates):
            cand_probs = probs[idx]
            top_idx = int(np.argmax(cand_probs))
            top_conf = float(cand_probs[top_idx])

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

                if cls_name != "non_screw":
                    sin_val, cos_val, dx_sub, dy_sub = poses_np[idx]
                    
                    raw_deg = vector_to_angle_deg(sin_val, cos_val)
                    cand.rotation_deg = round(canonicalize_angle(raw_deg, cls_name), 2)

                    dx_clamped = float(np.clip(dx_sub, -2.5, 2.5))
                    dy_clamped = float(np.clip(dy_sub, -2.5, 2.5))
                    sub_x = float(cand.center["x"]) + dx_clamped
                    sub_y = float(cand.center["y"]) + dy_clamped
                    cand.subpixel_center = (round(sub_x, 3), round(sub_y, 3))

                    d_out, d_in = estimate_screw_dimensions(cand.radius, cls_name)
                    cand.outer_diameter_px = d_out
                    cand.inner_drive_size_px = d_in
                else:
                    cand.rotation_deg = 0.0
                    cand.subpixel_center = (float(cand.center["x"]), float(cand.center["y"]))
                    cand.outer_diameter_px = round(2.0 * cand.radius, 2)
                    cand.inner_drive_size_px = 0.0

        return candidates
