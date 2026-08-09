"""
Pipeline de Avaliação, Matriz de Confusão e Benchmark de Latência da ScrewClassifierNet.
"""

import os
import time
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch

from screw_detector.dataset_generator import ScrewDatasetGenerator, CLASS_NAMES, IDX_TO_CLASS
from screw_detector.models_nn import create_model


def evaluate_model(
    weights_path: str = "weights/best_screw_classifier.pth",
    output_dir: str = "weights",
    num_test_per_class: int = 300
):
    """
    Avalia o modelo treinado, plota a matriz de confusão e calcula métricas completas.
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")  # Avaliação em CPU para teste de latência realista de linha de produção

    # 1. Carregar modelo
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Arquivo de pesos não encontrado: {weights_path}")

    model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(device)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"[+] Pesos carregados com sucesso: '{weights_path}' (Época {checkpoint.get('epoch', '?')})")

    # 2. Gerar dados de teste independentes (seed 999)
    print(f"[+] Gerando {num_test_per_class * len(CLASS_NAMES)} amostras de teste com Domain Randomization...")
    generator = ScrewDatasetGenerator(seed=999)
    patches, features, labels = generator.generate_dataset(num_samples_per_class=num_test_per_class)

    patches_tensor = torch.tensor(patches, dtype=torch.float32).unsqueeze(1).to(device)
    features_tensor = torch.tensor(features, dtype=torch.float32).to(device)
    labels_tensor = torch.tensor(labels, dtype=torch.long).to(device)

    # 3. Inferência em lote
    with torch.no_grad():
        logits = model(patches_tensor, features_tensor)
        probs = torch.softmax(logits, dim=1).numpy()
        preds = np.argmax(probs, axis=1)

    y_true = labels
    y_pred = preds

    # 4. Relatório de Classificação
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, output_dict=True)
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)

    print("\n" + "=" * 70)
    print("  RELATÓRIO DE CLASSIFICAÇÃO (TEST SET)")
    print("=" * 70)
    print(report_text)
    print("=" * 70)

    overall_acc = report["accuracy"]
    non_screw_f1 = report["non_screw"]["f1-score"]
    non_screw_recall = report["non_screw"]["recall"]

    print(f"[+] Acurácia Global: {overall_acc * 100:.2f}%")
    print(f"[+] Recall em 'non_screw' (Falsos Positivos): {non_screw_recall * 100:.2f}%")
    print(f"[+] F1-Score em 'non_screw': {non_screw_f1 * 100:.2f}%")

    # 5. Matriz de Confusão
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
    cax = ax.matshow(cm_normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(cax)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="left", fontsize=11)
    ax.set_yticklabels(CLASS_NAMES, fontsize=11)
    ax.set_xlabel("Classe Predita", fontsize=12, labelpad=10)
    ax.set_ylabel("Classe Real (Ground Truth)", fontsize=12)
    ax.set_title("Matriz de Confusão Normalizada - ScrewClassifierNet", fontsize=14, pad=20)

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            val_pct = cm_normalized[i, j] * 100.0
            count = cm[i, j]
            text_color = "white" if cm_normalized[i, j] > 0.5 else "black"
            ax.text(j, i, f"{val_pct:.1f}%\n({count})", ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")

    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"[+] Matriz de Confusão salva em: '{cm_path}'")

    # 6. Benchmark de Latência de Inferência (CPU)
    print("\n[+] Executando benchmark de latência de inferência no CPU...")
    # Warmup
    sample_patch = patches_tensor[:1]
    sample_feat = features_tensor[:1]
    for _ in range(50):
        _ = model(sample_patch, sample_feat)

    # Medição individual (1 patch por vez)
    latencies = []
    for i in range(200):
        p = patches_tensor[i:i+1]
        f = features_tensor[i:i+1]
        t_start = time.perf_counter()
        _ = model(p, f)
        t_end = time.perf_counter()
        latencies.append((t_end - t_start) * 1000.0)  # ms

    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    print(f"    - Latência média por candidato: {avg_latency:.3f} ms (P95: {p95_latency:.3f} ms)")
    print(f"    - Throughput estimado: {1000.0 / avg_latency:.1f} candidatos/segundo no CPU\n")

    return report, cm


if __name__ == "__main__":
    evaluate_model()
