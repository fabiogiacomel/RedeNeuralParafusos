"""
Script de Treinamento Multi-Tarefa da ScrewPoseAndClassNet (Classificação + Pose 2D).
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from screw_detector.dataset_generator import ScrewDatasetGenerator, CLASS_NAMES, CLASS_TO_IDX
from screw_detector.models_nn import ScrewPoseAndClassNet, create_model
from screw_detector.pose_estimator import vector_to_angle_deg, canonicalize_angle, angular_distance_with_symmetry


def train_pose_model(
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    num_samples_per_class: int = 1200,
    save_dir: str = "weights"
) -> str:
    """
    Treina a rede multi-tarefa com máscara condicional de perda para amostras de parafusos.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Dispositivo de treinamento: {device}")

    os.makedirs(save_dir, exist_ok=True)
    best_weights_path = os.path.join(save_dir, "best_screw_pose_classifier.pth")

    # 1. Carregar dataset multi-tarefa com Domain Randomization
    generator = ScrewDatasetGenerator(seed=42)
    train_loader, val_loader, test_loader = generator.create_dataloaders(
        num_samples_per_class=num_samples_per_class,
        batch_size=batch_size,
        splits=(0.70, 0.15, 0.15)
    )

    # 2. Inicialização do modelo multi-tarefa
    model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(device)
    num_params = model.count_parameters()
    print(f"[+] Modelo Multi-Tarefa: ScrewPoseAndClassNet ({num_params:,} parâmetros)")

    cls_criterion = nn.CrossEntropyLoss()
    pose_criterion = nn.SmoothL1Loss()

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    non_screw_idx = CLASS_TO_IDX["non_screw"]
    best_metric_score = float("inf")

    print("\n" + "=" * 80)
    print(f"{'Época':<8} | {'Loss Total':<11} | {'Acc Cls':<10} | {'MAE Rot(°)':<11} | {'Erro Subpx':<11} | {'Tempo'}")
    print("=" * 80)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # --- Treinamento ---
        model.train()
        running_total_loss = 0.0
        correct_train = 0
        total_train = 0

        for patches, features, labels, poses in train_loader:
            patches = patches.to(device)
            features = features.to(device)
            labels = labels.to(device)
            poses = poses.to(device)

            optimizer.zero_grad()
            logits, pred_poses = model(patches, features)

            # Perda de Classificação
            loss_cls = cls_criterion(logits, labels)

            # Máscara condicional de perda de pose: apenas amostras de parafusos
            is_screw = (labels != non_screw_idx)
            if is_screw.sum() > 0:
                p_screw_pred = pred_poses[is_screw]
                p_screw_tgt = poses[is_screw]

                # Perda de rotação (sin, cos) + perda de centro (dx, dy)
                loss_rot = pose_criterion(p_screw_pred[:, :2], p_screw_tgt[:, :2])
                loss_pos = pose_criterion(p_screw_pred[:, 2:], p_screw_tgt[:, 2:])
                loss_pose = 1.5 * loss_rot + 1.0 * loss_pos
            else:
                loss_pose = torch.tensor(0.0, device=device)

            total_loss = loss_cls + loss_pose
            total_loss.backward()
            optimizer.step()

            running_total_loss += total_loss.item() * patches.size(0)
            _, preds = torch.max(logits, 1)
            correct_train += (preds == labels).sum().item()
            total_train += patches.size(0)

        scheduler.step()

        # --- Validação ---
        model.eval()
        correct_val = 0
        total_val = 0
        rot_errors = []
        center_errors = []

        with torch.no_grad():
            for patches, features, labels, poses in val_loader:
                patches = patches.to(device)
                features = features.to(device)
                labels = labels.to(device)
                poses = poses.to(device)

                logits, pred_poses = model(patches, features)
                _, preds = torch.max(logits, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

                # Cálculo de erros de pose para parafusos
                for i in range(labels.size(0)):
                    lbl = labels[i].item()
                    if lbl != non_screw_idx:
                        cls_name = CLASS_NAMES[lbl]
                        tgt_sin, tgt_cos, tgt_dx, tgt_dy = poses[i].cpu().numpy()
                        pred_sin, pred_cos, pred_dx, pred_dy = pred_poses[i].cpu().numpy()

                        tgt_deg = vector_to_angle_deg(tgt_sin, tgt_cos)
                        pred_deg = vector_to_angle_deg(pred_sin, pred_cos)

                        # Erro angular com simetria
                        ang_err = angular_distance_with_symmetry(pred_deg, tgt_deg, cls_name)
                        rot_errors.append(ang_err)

                        # Erro euclidiano de centro sub-pixel
                        c_err = float(np.hypot(pred_dx - tgt_dx, pred_dy - tgt_dy))
                        center_errors.append(c_err)

        train_acc = correct_train / total_train
        val_acc = correct_val / total_val
        val_mae_rot = float(np.mean(rot_errors)) if rot_errors else 0.0
        val_err_center = float(np.mean(center_errors)) if center_errors else 0.0
        elapsed = time.time() - t0

        # Métrica combinada de validação: (1 - acc) + (mae_rot / 100) + err_center
        combined_metric = (1.0 - val_acc) * 10.0 + (val_mae_rot / 10.0) + val_err_center
        is_best = combined_metric < best_metric_score

        if is_best:
            best_metric_score = combined_metric
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
                "val_mae_rot": val_mae_rot,
                "val_err_center": val_err_center,
                "class_names": CLASS_NAMES,
                "num_params": num_params
            }, best_weights_path)
            marker = "(*)"
        else:
            marker = ""

        print(
            f"Ep {epoch:02d}/{epochs:02d} | "
            f"{running_total_loss / total_train:9.4f}   | "
            f"{val_acc * 100:7.2f}%   | "
            f"{val_mae_rot:7.2f}°    | "
            f"{val_err_center:7.3f} px   | "
            f"{elapsed:4.1f}s {marker}"
        )

    print("=" * 80)
    print(f"[+] Treinamento Multi-Tarefa concluído em {time.time() - start_time:.1f}s.")
    print(f"[+] Melhores pesos salvos em: '{best_weights_path}'\n")

    return best_weights_path


if __name__ == "__main__":
    train_pose_model(epochs=25, batch_size=64, num_samples_per_class=1200)
