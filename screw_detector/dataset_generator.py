"""
Módulo de geração de dataset sintético com Domain Randomization e PyTorch Dataset/DataLoader.
"""

import math
import random
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .config import DetectorConfig
from .features import FeatureExtractor, normalize_feature_vector
from .geometry import RawCandidate
from .preprocessor import ImagePreprocessor
from .pose_estimator import canonicalize_angle


CLASS_NAMES = ["phillips", "torx", "fenda", "allen", "non_screw"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}


class ScrewDataset(Dataset):
    """
    Dataset PyTorch para treinamento multi-tarefa da ScrewPoseAndClassNet.
    Retorna (patch_tensor, feature_tensor, label_tensor, pose_tensor).
    """

    def __init__(
        self,
        patches: np.ndarray,       # (N, 32, 32) float32 [0, 1]
        features: np.ndarray,      # (N, 5) float32 normalizado
        labels: np.ndarray,        # (N,) int64
        poses: Optional[np.ndarray] = None # (N, 4) float32 [sin, cos, dx, dy]
    ):
        self.patches = torch.tensor(patches, dtype=torch.float32).unsqueeze(1)  # (N, 1, 32, 32)
        self.features = torch.tensor(features, dtype=torch.float32)            # (N, 5)
        self.labels = torch.tensor(labels, dtype=torch.long)                  # (N,)
        
        if poses is not None:
            self.poses = torch.tensor(poses, dtype=torch.float32)             # (N, 4)
        else:
            # Fallback com zeros
            self.poses = torch.zeros((len(labels), 4), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.patches[idx], self.features[idx], self.labels[idx], self.poses[idx]


class ScrewDatasetGenerator:
    """
    Gerador paramétrico de amostras de treinamento com Domain Randomization e alvos de Pose 2D:
    - 5 Classes balanceadas (phillips, torx, fenda, allen, non_screw)
    - Rotações aleatórias 0-360° com alvos contínuos (sin, cos)
    - Jitter espacial no centro com alvos de deslocamento sub-pixel (dx, dy)
    - Variação de iluminação, contraste, ruído gaussiano, graxa e arranhões
    """

    def __init__(self, seed: Optional[int] = 42):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)

        self.config = DetectorConfig()
        self.preprocessor = ImagePreprocessor(self.config)
        self.feature_extractor = FeatureExtractor(self.config)

    def _render_background(self, size: int = 64) -> np.ndarray:
        """Gera fundo sintético com cores e texturas realistas de PCB e carcaças."""
        bg_type = random.choice(["pcb_green", "pcb_blue", "dark_metal", "gray_plastic"])
        if bg_type == "pcb_green":
            base_color = (random.randint(15, 35), random.randint(50, 90), random.randint(15, 35))
        elif bg_type == "pcb_blue":
            base_color = (random.randint(60, 110), random.randint(30, 60), random.randint(15, 30))
        elif bg_type == "dark_metal":
            v = random.randint(25, 60)
            base_color = (v, v, v)
        else:
            v = random.randint(70, 120)
            base_color = (v, v, v)

        bg = np.full((size, size, 3), base_color, dtype=np.uint8)

        # Adiciona trilhas de circuito aleatórias
        if random.random() < 0.6:
            for _ in range(random.randint(1, 3)):
                p1 = (random.randint(0, size), random.randint(0, size))
                p2 = (random.randint(0, size), random.randint(0, size))
                trace_color = (
                    min(255, base_color[0] + random.randint(20, 60)),
                    min(255, base_color[1] + random.randint(30, 80)),
                    min(255, base_color[2] + random.randint(20, 60))
                )
                cv2.line(bg, p1, p2, trace_color, random.choice([1, 2]))

        return bg

    def _render_sample(self, class_name: str, size: int = 64) -> Tuple[np.ndarray, float, float, float, float]:
        """
        Renderiza uma amostra sintética da classe desejada.
        
        Retorna:
            (img_bgr, cx, cy, radius, rotation_deg)
        """
        img = self._render_background(size)
        
        # Jitter espacial do centro (+/- 2.0px)
        cx = (size / 2.0) + random.uniform(-2.0, 2.0)
        cy = (size / 2.0) + random.uniform(-2.0, 2.0)
        radius = random.uniform(14.0, 22.0)
        
        icx, icy = int(round(cx)), int(round(cy))
        ir = int(round(radius))
        rotation_deg = random.uniform(-180.0, 180.0)

        if class_name in ["phillips", "torx", "fenda", "allen"]:
            # Cabeça metálica do parafuso
            metal_intensity = random.randint(170, 235)
            rim_color = (metal_intensity - 30, metal_intensity - 30, metal_intensity - 30)
            face_color = (metal_intensity, metal_intensity, metal_intensity)
            
            # Anel externo e chanfro
            cv2.circle(img, (icx, icy), ir + 1, rim_color, 2, cv2.LINE_AA)
            cv2.circle(img, (icx, icy), ir, face_color, -1, cv2.LINE_AA)
            cv2.circle(img, (icx, icy), ir, (metal_intensity - 60, metal_intensity - 60, metal_intensity - 60), 1, cv2.LINE_AA)

            # Rotação da ranhura
            angle_rad = math.radians(rotation_deg)
            slot_color = (random.randint(15, 45), random.randint(15, 45), random.randint(15, 45))

            if class_name == "phillips":
                # Cruz central (+)
                slot_w = max(2, int(0.18 * ir))
                slot_l = int(0.65 * ir)
                
                for rot in [angle_rad, angle_rad + (math.pi / 2.0)]:
                    dx = slot_l * math.cos(rot)
                    dy = slot_l * math.sin(rot)
                    cv2.line(img, (int(round(cx - dx)), int(round(cy - dy))),
                             (int(round(cx + dx)), int(round(cy + dy))), slot_color, slot_w * 2, cv2.LINE_AA)

            elif class_name == "torx":
                # Estrela de 6 pontas (Torx)
                slot_w = max(2, int(0.16 * ir))
                slot_l = int(0.55 * ir)
                for i in range(3):
                    rot = angle_rad + (i * math.pi / 3.0)
                    dx = slot_l * math.cos(rot)
                    dy = slot_l * math.sin(rot)
                    cv2.line(img, (int(round(cx - dx)), int(round(cy - dy))),
                             (int(round(cx + dx)), int(round(cy + dy))), slot_color, slot_w * 2, cv2.LINE_AA)

            elif class_name == "fenda":
                # Ranhura simples linear (-)
                slot_w = max(2, int(0.20 * ir))
                slot_l = int(0.72 * ir)
                dx = slot_l * math.cos(angle_rad)
                dy = slot_l * math.sin(angle_rad)
                cv2.line(img, (int(round(cx - dx)), int(round(cy - dy))),
                         (int(round(cx + dx)), int(round(cy + dy))), slot_color, slot_w * 2, cv2.LINE_AA)

            elif class_name == "allen":
                # Soquete hexagonal
                r_hex = int(0.48 * ir)
                hex_pts = []
                for i in range(6):
                    rot = angle_rad + (i * math.pi / 3.0)
                    hx = int(round(cx + r_hex * math.cos(rot)))
                    hy = int(round(cy + r_hex * math.sin(rot)))
                    hex_pts.append([hx, hy])
                pts_arr = np.array(hex_pts, np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(img, [pts_arr], slot_color, cv2.LINE_AA)

        elif class_name == "non_screw":
            rotation_deg = 0.0
            subtype = random.choice(["capacitor", "empty_hole", "solder_pad", "pcb_artifact"])
            
            if subtype == "capacitor":
                cap_val = random.randint(160, 210)
                cv2.circle(img, (icx, icy), ir, (cap_val, cap_val, cap_val), -1, cv2.LINE_AA)
                cv2.circle(img, (icx, icy), ir, (cap_val - 70, cap_val - 70, cap_val - 70), 2, cv2.LINE_AA)
                cv2.line(img, (icx - ir // 2, icy - ir // 2), (icx + ir // 2, icy + ir // 2), (cap_val - 50, cap_val - 50, cap_val - 50), 1, cv2.LINE_AA)
                cv2.line(img, (icx + ir // 2, icy - ir // 2), (icx - ir // 2, icy + ir // 2), (cap_val - 50, cap_val - 50, cap_val - 50), 1, cv2.LINE_AA)

            elif subtype == "empty_hole":
                hole_val = random.randint(10, 30)
                cv2.circle(img, (icx, icy), ir, (hole_val, hole_val, hole_val), -1, cv2.LINE_AA)
                cv2.circle(img, (icx, icy), ir, (80, 80, 80), 2, cv2.LINE_AA)

            elif subtype == "solder_pad":
                solder_val = random.randint(190, 240)
                cv2.circle(img, (icx, icy), ir, (solder_val, solder_val, solder_val), -1, cv2.LINE_AA)
                cv2.circle(img, (icx, icy), ir, (solder_val - 40, solder_val - 40, solder_val - 40), 1, cv2.LINE_AA)

            else:
                chip_val = random.randint(20, 50)
                cv2.rectangle(img, (icx - ir, icy - ir), (icx + ir, icy + ir), (chip_val, chip_val, chip_val), -1)

        return img, cx, cy, radius, rotation_deg

    def _apply_domain_randomization(self, img: np.ndarray) -> np.ndarray:
        """Aplica variações de iluminação, ruído, manchas e riscos."""
        augmented = img.astype(np.float32)

        # 1. Variação de brilho e contraste
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-25.0, 25.0)
        augmented = augmented * alpha + beta

        # 2. Correção Gama aleatória
        gamma = random.uniform(0.75, 1.35)
        augmented = np.clip(augmented, 0.0, 255.0)
        augmented = 255.0 * ((augmented / 255.0) ** gamma)

        # 3. Ruído Gaussiano
        noise_sigma = random.uniform(2.0, 10.0)
        noise = np.random.normal(0, noise_sigma, augmented.shape).astype(np.float32)
        augmented += noise

        # 4. Manchas de graxa / sujeira escura
        if random.random() < 0.4:
            dirt_mask = np.zeros(img.shape[:2], dtype=np.uint8)
            for _ in range(random.randint(1, 3)):
                dx = random.randint(10, img.shape[1] - 10)
                dy = random.randint(10, img.shape[0] - 10)
                dr = random.randint(3, 8)
                cv2.circle(dirt_mask, (dx, dy), dr, 255, -1)
            dirt_mask = cv2.GaussianBlur(dirt_mask, (9, 9), 3.0)
            dirt_factor = 1.0 - (dirt_mask.astype(np.float32) / 255.0) * random.uniform(0.3, 0.7)
            augmented *= dirt_factor[:, :, np.newaxis]

        # 5. Arranhões finos no metal
        if random.random() < 0.4:
            scratch_layer = np.zeros(img.shape[:2], dtype=np.uint8)
            for _ in range(random.randint(1, 2)):
                sx1, sy1 = random.randint(5, img.shape[1] - 5), random.randint(5, img.shape[0] - 5)
                sx2, sy2 = sx1 + random.randint(-15, 15), sy1 + random.randint(-15, 15)
                cv2.line(scratch_layer, (sx1, sy1), (sx2, sy2), 255, 1)
            scratch_mask = scratch_layer.astype(np.float32) / 255.0
            scratch_color = random.choice([240.0, 40.0])
            for c in range(3):
                augmented[:, :, c] = augmented[:, :, c] * (1.0 - scratch_mask) + scratch_color * scratch_mask

        return np.clip(augmented, 0.0, 255.0).astype(np.uint8)

    def generate_single_sample(self, class_name: str) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """
        Gera uma amostra completa com alvos de pose:
        (patch_32x32, normalized_features_5d, class_idx, pose_target_4d).
        """
        img_raw, cx, cy, radius, rotation_deg = self._render_sample(class_name, size=64)
        img_aug = self._apply_domain_randomization(img_raw)

        # Pré-processamento e extração de características geométricas
        prep = self.preprocessor.preprocess(img_aug)
        cand = RawCandidate(x=cx, y=cy, radius=radius, source="synthetic", initial_circularity=0.92)

        feat_vec, _ = self.feature_extractor.calculate_features(prep, cand)
        norm_feat = normalize_feature_vector(feat_vec)

        # Recorte do patch 32x32 fixo centrado na janela nominal (32, 32)
        gray = prep.gray
        half_w = 16
        center_nom = 32
        
        crop = gray[center_nom - half_w : center_nom + half_w, center_nom - half_w : center_nom + half_w]
        if crop.shape != (32, 32):
            crop = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)

        patch_32x32 = (crop.astype(np.float32) / 255.0).clip(0.0, 1.0)
        label_idx = CLASS_TO_IDX[class_name]

        # Alvo de pose 4-d: [sin(theta_canonical), cos(theta_canonical), dx, dy]
        # dx e dy são o desvio do centro físico real em relação ao centro do crop (32.0)
        dx_subpixel = float(cx - 32.0)
        dy_subpixel = float(cy - 32.0)
        
        if class_name == "non_screw":
            sin_val, cos_val = 0.0, 1.0
            dx_subpixel, dy_subpixel = 0.0, 0.0
        else:
            # Canonicaliza o ângulo da ranhura para a simetria fundamental da classe
            canonical_deg = canonicalize_angle(rotation_deg, class_name)
            rad = math.radians(canonical_deg)
            sin_val = math.sin(rad)
            cos_val = math.cos(rad)

        pose_target = np.array([sin_val, cos_val, dx_subpixel, dy_subpixel], dtype=np.float32)

        return patch_32x32, norm_feat, label_idx, pose_target

    def generate_dataset(self, num_samples_per_class: int = 1200) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Gera um conjunto de dados balanceado para todas as 5 classes com alvos de pose.
        
        Retorna:
            (patches, features, labels, poses)
        """
        patches_list = []
        features_list = []
        labels_list = []
        poses_list = []

        total_samples = num_samples_per_class * len(CLASS_NAMES)
        print(f"[*] Gerando dataset multi-tarefa sintético: {total_samples} amostras ({num_samples_per_class}/classe)...")

        for class_name in CLASS_NAMES:
            for _ in range(num_samples_per_class):
                patch, feat, label, pose = self.generate_single_sample(class_name)
                patches_list.append(patch)
                features_list.append(feat)
                labels_list.append(label)
                poses_list.append(pose)

        # Embaralhamento determinístico conjunto
        combined = list(zip(patches_list, features_list, labels_list, poses_list))
        random.shuffle(combined)
        
        shuffled_patches, shuffled_features, shuffled_labels, shuffled_poses = zip(*combined)

        patches_arr = np.array(shuffled_patches, dtype=np.float32)
        features_arr = np.array(shuffled_features, dtype=np.float32)
        labels_arr = np.array(shuffled_labels, dtype=np.int64)
        poses_arr = np.array(shuffled_poses, dtype=np.float32)

        return patches_arr, features_arr, labels_arr, poses_arr

    def create_dataloaders(
        self,
        num_samples_per_class: int = 1200,
        batch_size: int = 64,
        splits: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Gera os DataLoaders de Treino, Validação e Teste divididos conforme splits.
        """
        patches, features, labels, poses = self.generate_dataset(num_samples_per_class=num_samples_per_class)
        total = len(labels)

        train_size = int(total * splits[0])
        val_size = int(total * splits[1])

        # Splits
        p_train, f_train, l_train, pos_train = patches[:train_size], features[:train_size], labels[:train_size], poses[:train_size]
        p_val, f_val, l_val, pos_val = patches[train_size:train_size+val_size], features[train_size:train_size+val_size], labels[train_size:train_size+val_size], poses[train_size:train_size+val_size]
        p_test, f_test, l_test, pos_test = patches[train_size+val_size:], features[train_size+val_size:], labels[train_size+val_size:], poses[train_size+val_size:]

        train_ds = ScrewDataset(p_train, f_train, l_train, pos_train)
        val_ds = ScrewDataset(p_val, f_val, l_val, pos_val)
        test_ds = ScrewDataset(p_test, f_test, l_test, pos_test)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

        print(f"[+] DataLoaders Multi-Tarefa criados -> Treino: {len(train_ds)}, Validação: {len(val_ds)}, Teste: {len(test_ds)}")
        return train_loader, val_loader, test_loader
