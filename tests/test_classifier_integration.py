"""
Testes unitários para a integração do classificador e exportação ONNX.
"""

import os
import numpy as np
import pytest
import torch

from screw_detector import (
    ScrewCandidate,
    ScrewClassifierInference,
    create_model,
    export_to_onnx,
    detect_and_classify_screws
)


@pytest.fixture
def dummy_weights(tmp_path):
    """Cria um checkpoint dummy temporário para testar o carregamento."""
    weights_path = str(tmp_path / "test_weights.pth")
    model = create_model(num_classes=5, feature_dim=5)
    torch.save({
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "class_names": ["phillips", "torx", "fenda", "allen", "non_screw"]
    }, weights_path)
    return weights_path


def test_classifier_inference_and_fallback(dummy_weights):
    """Valida a inferência do classificador e a política de incerteza."""
    classifier = ScrewClassifierInference(
        weights_path=dummy_weights,
        uncertainty_threshold=0.60
    )

    # Cria candidato de teste
    cand = ScrewCandidate(
        candidate_id=1,
        center={"x": 50, "y": 50},
        radius=20.0,
        combined_math_score=0.85,
        feature_vector=[0.95, 20.0, 0.88, 120.0, 60.0],
        patch_32x32=np.ones((32, 32), dtype=np.float32) * 0.5
    )

    classified = classifier.classify_candidates([cand])
    assert len(classified) == 1
    assert classified[0].predicted_class in ["phillips", "torx", "fenda", "allen", "non_screw", "uncertain"]
    assert classified[0].confidence is not None
    assert 0.0 <= classified[0].confidence <= 1.0


def test_onnx_export(dummy_weights, tmp_path):
    """Valida a exportação para o formato ONNX."""
    onnx_path = str(tmp_path / "test_model.onnx")
    out = export_to_onnx(weights_path=dummy_weights, output_onnx_path=onnx_path)

    assert os.path.exists(out)
    assert os.path.getsize(out) > 1000  # Arquivo ONNX válido não vazio
