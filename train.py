"""
Script de Treinamento da Rede Neural Híbrida ScrewClassifierNet.
"""

import os
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from screw_detector.dataset_generator import ScrewDatasetGenerator, CLASS_NAMES
from screw_detector.models_nn import ScrewClassifierNet, create_model


def train_model(
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    num_samples_per_class: int = 1200,
    save_dir: str = "weights"
) -> str:
    """
    Executa o treinamento da ScrewClassifierNet e salva o melhor checkpoint.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Utilizando dispositivo: {device}")

    # 1. Criação do diretório de pesos
    os.makedirs(save_dir, exist_ok=True)
    best_weights_path = os.path.join(save_dir, "best_screw_classifier.pth")

    # 2. Geração dos DataLoaders com Domain Randomization
    generator = ScrewDatasetGenerator(seed=42)
    train_loader, val_loader, test_loader = generator.create_dataloaders(
        num_samples_per_class=num_samples_per_class,
        batch_size=batch_size,
        splits=(0.70, 0.15, 0.15)
    )

    # 3. Inicialização do Modelo
    model = create_model(num_classes=len(CLASS_NAMES), feature_dim=5).to(device)
    num_params = model.count_parameters()
    print(f"[+] Modelo instanciado: ScrewClassifierNet ({num_params:,} parâmetros)")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_val_loss = float("inf")

    print("\n" + "=" * 70)
    print(f"{'Época':<8} | {'Loss Treino':<12} | {'Acc Treino':<12} | {'Loss Val':<12} | {'Acc Val':<10} | {'Tempo'}")
    print("=" * 70)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # --- Treinamento ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for patches, features, labels in train_loader:
            patches = patches.to(device)
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(patches, features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * patches.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += patches.size(0)

        scheduler.step()

        train_loss = running_loss / total_train
        train_acc = correct_train / total_train

        # --- Validação ---
        model.eval()
        val_loss_running = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for patches, features, labels in val_loader:
                patches = patches.to(device)
                features = features.to(device)
                labels = labels.to(device)

                outputs = model(patches, features)
                loss = criterion(outputs, labels)

                val_loss_running += loss.item() * patches.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += patches.size(0)

        val_loss = val_loss_running / total_val
        val_acc = correct_val / total_val
        elapsed = time.time() - t0

        is_best = val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss)
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": CLASS_NAMES,
                "num_params": num_params
            }, best_weights_path)
            best_marker = "(*)"
        else:
            best_marker = ""

        print(
            f"Ep {epoch:02d}/{epochs:02d} | "
            f"{train_loss:10.4f}  | "
            f"{train_acc * 100:9.2f}%   | "
            f"{val_loss:10.4f}  | "
            f"{val_acc * 100:7.2f}% {best_marker:<3} | "
            f"{elapsed:4.1f}s"
        )

    total_time = time.time() - start_time
    print("=" * 70)
    print(f"[+] Treinamento concluído em {total_time:.1f}s. Melhor Val Acc: {best_val_acc * 100:.2f}%")
    print(f"[+] Pesos salvos em: '{best_weights_path}'")

    # --- Avaliação Rápida no Test Set ---
    checkpoint = torch.load(best_weights_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    correct_test = 0
    total_test = 0
    with torch.no_grad():
        for patches, features, labels in test_loader:
            patches = patches.to(device)
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(patches, features)
            _, preds = torch.max(outputs, 1)
            correct_test += (preds == labels).sum().item()
            total_test += labels.size(0)

    test_acc = correct_test / total_test
    print(f"[+] Acurácia Final no Conjunto de Teste: {test_acc * 100:.2f}%\n")

    return best_weights_path


if __name__ == "__main__":
    train_model(epochs=25, batch_size=64, num_samples_per_class=1200)
