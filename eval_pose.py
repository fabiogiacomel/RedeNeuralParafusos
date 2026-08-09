"""
Pipeline de Avaliação Completa de Classificação e Estimação de Pose 2D (ScrewPoseAndClassNet).
"""

import os
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch

from screw_detector.dataset_generator import ScrewDatasetGenerator, CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS
from screw_detector.models_nn import create_model
from screw_detector.pose_estimator import vector_to_angle_deg, canonicalize_angle, angular_distance_with_symmetry


def evaluate_pose_model(
    weights_path: str = "weights/best_screw_pose_classifier.pth",
    output_dir: str = "weights",
    num_test_per_class: int = 300
):
    """
    Avalia a rede multi-tarefa calculando acurácia, MAE de rotação por classe e erro de centro sub-pixel.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Arquivo de pesos não encontrado: {weights_path}")

    model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(device)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[+] Pesos multi-tarefa carregados: '{weights_path}' (Época {checkpoint.get('epoch', '?')})")

    # 1. Gerar conjunto de teste independente (seed 888)
    print(f"[+] Gerando {num_test_per_class * len(CLASS_NAMES)} amostras de teste...")
    generator = ScrewDatasetGenerator(seed=888)
    patches, features, labels, poses = generator.generate_dataset(num_samples_per_class=num_test_per_class)

    patches_tensor = torch.tensor(patches, dtype=torch.float32).unsqueeze(1).to(device)
    features_tensor = torch.tensor(features, dtype=torch.float32).to(device)

    # 2. Inferência multi-tarefa
    with torch.no_grad():
        logits, pred_poses = model(patches_tensor, features_tensor)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)
        pred_poses_np = pred_poses.numpy()

    # 3. Métricas de Classificação
    y_true = labels
    y_pred = preds
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\n" + "=" * 75)
    print("  RELATÓRIO DE CLASSIFICAÇÃO (TEST SET)")
    print("=" * 75)
    print(report_text)
    print("=" * 75)

    # 4. Métricas de Pose 2D (Erro Angular e Centro Sub-pixel)
    errors_by_class = {cls: [] for cls in ["phillips", "torx", "fenda", "allen"]}
    center_errors_list = []
    all_ang_errors = []

    for i in range(len(labels)):
        true_lbl = labels[i]
        cls_name = IDX_TO_CLASS[true_lbl]

        if cls_name != "non_screw":
            tgt_sin, tgt_cos, tgt_dx, tgt_dy = poses[i]
            pred_sin, pred_cos, pred_dx, pred_dy = pred_poses_np[i]

            tgt_deg = vector_to_angle_deg(tgt_sin, tgt_cos)
            pred_deg = vector_to_angle_deg(pred_sin, pred_cos)

            ang_err = angular_distance_with_symmetry(pred_deg, tgt_deg, cls_name)
            errors_by_class[cls_name].append(ang_err)
            all_ang_errors.append(ang_err)

            c_err = float(np.hypot(pred_dx - tgt_dx, pred_dy - tgt_dy))
            center_errors_list.append(c_err)

    print("\n" + "=" * 75)
    print("  DESEMPENHO DE ESTIMAÇÃO DE POSE 2D E SUB-PIXEL")
    print("=" * 75)
    for cls_name, errs in errors_by_class.items():
        mae = float(np.mean(errs)) if errs else 0.0
        p95 = float(np.percentile(errs, 95)) if errs else 0.0
        print(f"  * {cls_name.upper():<10} -> MAE Rotação: {mae:5.2f}°  (P95: {p95:5.2f}°)")

    overall_mae_rot = float(np.mean(all_ang_errors))
    overall_mean_center = float(np.mean(center_errors_list))
    p95_center = float(np.percentile(center_errors_list, 95))

    print("-" * 75)
    print(f"  * MAE Global de Orientação Angular: {overall_mae_rot:.2f}°")
    print(f"  * Erro Médio de Centro Sub-pixel:   {overall_mean_center:.3f} px (P95: {p95_center:.3f} px)")
    print("=" * 75)

    # 5. Gráfico de Distribuição dos Erros de Pose
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    
    # Histograma do Erro Angular
    ax1.hist(all_ang_errors, bins=30, color="#1f77b4", edgecolor="black", alpha=0.8)
    ax1.axvline(overall_mae_rot, color="red", linestyle="--", linewidth=2, label=f"MAE = {overall_mae_rot:.2f}°")
    ax1.set_xlabel("Erro Angular Absoluto (°)", fontsize=11)
    ax1.set_ylabel("Frequência de Amostras", fontsize=11)
    ax1.set_title("Distribuição do Erro de Orientação Angular", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Histograma do Erro de Centro Sub-pixel
    ax2.hist(center_errors_list, bins=30, color="#2ca02c", edgecolor="black", alpha=0.8)
    ax2.axvline(overall_mean_center, color="red", linestyle="--", linewidth=2, label=f"Média = {overall_mean_center:.3f} px")
    ax2.set_xlabel("Erro Euclidiano de Centro (px)", fontsize=11)
    ax2.set_ylabel("Frequência de Amostras", fontsize=11)
    ax2.set_title("Distribuição do Erro de Centro Sub-pixel", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    pose_plot_path = os.path.join(output_dir, "pose_error_distribution.png")
    plt.savefig(pose_plot_path)
    plt.close()
    print(f"[+] Gráfico de distribuição de erro salvo em: '{pose_plot_path}'")

    # 6. Benchmark de Latência no CPU
    sample_p = patches_tensor[:1]
    sample_f = features_tensor[:1]
    for _ in range(50):
        _ = model(sample_p, sample_f)

    latencies = []
    for i in range(200):
        t0 = time.perf_counter()
        _ = model(patches_tensor[i:i+1], features_tensor[i:i+1])
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    avg_lat = np.mean(latencies)
    print(f"[+] Latência Multi-Tarefa em CPU: {avg_lat:.3f} ms / candidato (~{1000.0 / avg_lat:.0f} FPS)\n")

    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "mae_rotation_deg": overall_mae_rot,
        "mean_center_error_px": overall_mean_center,
        "avg_latency_ms": avg_lat
    }


if __name__ == "__main__":
    evaluate_pose_model()
