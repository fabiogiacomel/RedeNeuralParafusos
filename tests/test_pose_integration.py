"""
Testes unitários para integração de pose 2D, modelo ScrewCandidate estendido e exportação ONNX.
"""

import json
import os
import numpy as np
import pytest
import torch

from screw_detector import (
    ScrewCandidate,
    ScrewClassifierInference,
    create_model,
    export_to_onnx,
    detect_and_estimate_screw_pose
)


@pytest.fixture
def dummy_multitask_weights(tmp_path):
    """Cria um checkpoint multi-tarefa dummy para testes de inferência."""
    weights_path = str(tmp_path / "test_pose_weights.pth")
    model = create_model(num_classes=5, feature_dim=5)
    torch.save({
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "class_names": ["phillips", "torx", "fenda", "allen", "non_screw"]
    }, weights_path)
    return weights_path


def test_screw_candidate_phase3_fields(dummy_multitask_weights):
    """Valida os campos de pose 2D e serialização JSON no ScrewCandidate."""
    cand = ScrewCandidate(
        candidate_id=1,
        center={"x": 100, "y": 100},
        radius=20.0,
        combined_math_score=0.90,
        feature_vector=[0.95, 20.0, 0.90, 120.0, 60.0],
        patch_32x32=np.ones((32, 32), dtype=np.float32) * 0.5,
        predicted_class="phillips",
        confidence=0.98,
        rotation_deg=22.5,
        subpixel_center=(100.42, 99.78),
        outer_diameter_px=40.0,
        inner_drive_size_px=26.0
    )

    d = cand.to_dict(include_patch=False)
    assert d["candidate_id"] == 1
    assert d["rotation_deg"] == 22.5
    assert d["subpixel_center"] == {"x": 100.42, "y": 99.78}
    assert d["outer_diameter_px"] == 40.0
    assert d["inner_drive_size_px"] == 26.0

    json_str = cand.to_json(include_patch=False)
    parsed = json.loads(json_str)
    assert parsed["rotation_deg"] == 22.5
    assert parsed["subpixel_center"]["x"] == 100.42


def test_multitask_onnx_export(dummy_multitask_weights, tmp_path):
    """Valida a exportação ONNX da rede multi-tarefa com duas saídas (logits, pose_4d)."""
    onnx_path = str(tmp_path / "test_multitask.onnx")
    out = export_to_onnx(weights_path=dummy_multitask_weights, output_onnx_path=onnx_path)

    assert os.path.exists(out)
    assert os.path.getsize(out) > 1000
