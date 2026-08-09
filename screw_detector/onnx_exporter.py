"""
Utilitário de exportação do modelo PyTorch para formato ONNX para inferência otimizada.
"""

import os
from pathlib import Path
from typing import Optional, Union
import torch
import torch.nn as nn

from .models_nn import ScrewClassifierNet, create_model
from .dataset_generator import CLASS_NAMES


def export_to_onnx(
    weights_path: str = "weights/best_screw_pose_classifier.pth",
    output_onnx_path: str = "weights/screw_pose_classifier.onnx",
    opset_version: int = 14
) -> str:
    """
    Converte o checkpoint PyTorch para formato ONNX com saídas multi-tarefa (logits e pose_4d).
    """
    os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)
    device = torch.device("cpu")

    model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(device)
    if os.path.exists(weights_path):
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Tensores dummy para rastreamento de grafo
    dummy_patch = torch.randn(1, 1, 32, 32, dtype=torch.float32, device=device)
    dummy_features = torch.randn(1, 5, dtype=torch.float32, device=device)

    try:
        torch.onnx.export(
            model,
            (dummy_patch, dummy_features),
            output_onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["patch", "features"],
            output_names=["logits", "pose_4d"],
            dynamic_axes={
                "patch": {0: "batch_size"},
                "features": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "pose_4d": {0: "batch_size"}
            },
            dynamo=False
        )
        print(f"[+] Modelo multi-tarefa exportado com sucesso para ONNX: '{output_onnx_path}' ({os.path.getsize(output_onnx_path) / 1024:.1f} KB)")
        return output_onnx_path
    except Exception as e:
        print(f"[!] Aviso na exportação ONNX: {e}")
        raise


if __name__ == "__main__":
    export_to_onnx()
