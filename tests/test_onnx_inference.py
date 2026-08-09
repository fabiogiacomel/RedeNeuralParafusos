"""
Testes unitários para o módulo onnx_inference (ONNXRuntimeInference e aceleração por hardware).
"""

import os
import numpy as np
import pytest

from screw_detector.models import ScrewCandidate
from screw_detector.onnx_inference import ONNXRuntimeInference


def test_onnx_runtime_inference_forward_pass():
    """Valida o carregamento da sessão ONNX Runtime e a inferência direta em batch."""
    onnx_path = "weights/screw_pose_classifier.onnx"
    if not os.path.exists(onnx_path):
        pytest.skip(f"Modelo ONNX não encontrado em '{onnx_path}'")

    engine = ONNXRuntimeInference(onnx_model_path=onnx_path, uncertainty_threshold=0.60)
    assert engine.session is not None
    assert engine.active_provider in ["TensorRTExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider", "AzureExecutionProvider"]

    # Batch de teste (4 amostras)
    dummy_patches = np.random.uniform(0.0, 1.0, (4, 1, 32, 32)).astype(np.float32)
    dummy_features = np.random.uniform(0.0, 1.0, (4, 5)).astype(np.float32)

    logits, pose_4d = engine.infer(dummy_patches, dummy_features)

    assert logits.shape == (4, 5)
    assert pose_4d.shape == (4, 4)
    assert not np.isnan(logits).any()
    assert not np.isnan(pose_4d).any()


def test_onnx_classify_and_estimate_pose_candidates():
    """Valida o método classify_and_estimate_pose preenchendo candidatos."""
    onnx_path = "weights/screw_pose_classifier.onnx"
    if not os.path.exists(onnx_path):
        pytest.skip(f"Modelo ONNX não encontrado em '{onnx_path}'")

    engine = ONNXRuntimeInference(onnx_model_path=onnx_path, uncertainty_threshold=0.60)

    cand = ScrewCandidate(
        candidate_id=1,
        center={"x": 200, "y": 150},
        radius=22.0,
        combined_math_score=0.92,
        feature_vector=[0.95, 22.0, 0.88, 110.0, 55.0],
        patch_32x32=np.ones((32, 32), dtype=np.float32) * 0.5
    )

    results = engine.classify_and_estimate_pose([cand])
    assert len(results) == 1
    c = results[0]
    assert c.predicted_class in ["phillips", "torx", "fenda", "allen", "non_screw", "uncertain"]
    assert c.confidence is not None
    assert c.subpixel_center != (0.0, 0.0)
    assert c.outer_diameter_px > 0.0
