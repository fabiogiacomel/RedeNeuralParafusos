import math
from typing import Any, List, Optional
import cv2
import numpy as np

from .models import ScrewCandidate


CLASS_COLORS = {
    "phillips": (0, 255, 0),       # Verde
    "torx": (255, 215, 0),         # Azul Claro / Ciano BGR (0, 215, 255) -> (255, 215, 0)
    "fenda": (0, 215, 255),        # Amarelo
    "allen": (255, 0, 220),        # Magenta
    "non_screw": (0, 0, 255),      # Vermelho
    "uncertain": (160, 160, 160),  # Cinza
}


class CandidateVisualizer:
    """
    Renderiza marcações visuais, caixas delimitadoras, rótulos de classes e montagens de patches.
    """

    @staticmethod
    def draw_candidates(
        image: np.ndarray,
        candidates: List[ScrewCandidate],
        draw_labels: bool = True,
        show_class: bool = True
    ) -> np.ndarray:
        """
        Desenha os círculos, centros e rótulos informativos sobre a imagem.
        """
        annotated = image.copy()
        if len(annotated.shape) == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

        for cand in candidates:
            cx = cand.center["x"]
            cy = cand.center["y"]
            r = int(round(cand.radius))
            score = cand.combined_math_score
            pred_cls = cand.predicted_class

            # Determina a cor com base na classe predita ou no score
            if show_class and pred_cls:
                color = CLASS_COLORS.get(pred_cls, (0, 255, 0))
            else:
                if score >= 0.70:
                    color = (0, 255, 0)
                elif score >= 0.50:
                    color = (0, 215, 255)
                else:
                    color = (0, 140, 255)

            # Ponto central e centro sub-pixel
            sub_x, sub_y = cand.subpixel_center if cand.subpixel_center != (0.0, 0.0) else (float(cx), float(cy))
            isub_x, isub_y = int(round(sub_x)), int(round(sub_y))

            # Círculo externo
            cv2.circle(annotated, (cx, cy), r, color, 2, cv2.LINE_AA)
            
            # Centro sub-pixel (ponto vermelho e cruz fina)
            cv2.circle(annotated, (isub_x, isub_y), 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.drawMarker(annotated, (isub_x, isub_y), (0, 255, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)

            # Agulha de Orientação Angular (Theta) para parafusos
            if show_class and pred_cls and pred_cls not in ["non_screw", "uncertain"]:
                rot_deg = cand.rotation_deg
                rot_rad = math.radians(rot_deg)
                
                # Vetor de orientação principal
                arrow_len = float(r) * 0.95
                dx = arrow_len * math.cos(rot_rad)
                dy = arrow_len * math.sin(rot_rad)
                end_pt = (int(round(sub_x + dx)), int(round(sub_y + dy)))
                start_pt = (int(round(sub_x - dx)), int(round(sub_y - dy)))

                # Linha de orientação destacada
                cv2.line(annotated, start_pt, end_pt, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(annotated, end_pt, 3, (0, 255, 255), -1, cv2.LINE_AA)

            # Rótulo de texto completo
            if draw_labels:
                if show_class and pred_cls and cand.confidence is not None:
                    if pred_cls not in ["non_screw", "uncertain"]:
                        label = f"#{cand.candidate_id} {pred_cls.upper()} ({cand.confidence:.2f}) {cand.rotation_deg:+.1f}deg"
                    else:
                        label = f"#{cand.candidate_id} {pred_cls.upper()} ({cand.confidence:.2f})"
                else:
                    label = f"#{cand.candidate_id} ({score:.2f})"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.40
                thickness = 1
                
                (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                tx = cx - tw // 2
                ty = max(th + 4, cy - r - 6)

                cv2.rectangle(
                    annotated,
                    (tx - 3, ty - th - 3),
                    (tx + tw + 3, ty + baseline + 1),
                    (20, 20, 20),
                    -1
                )
                cv2.putText(annotated, label, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return annotated

    @staticmethod
    def create_patch_montage(
        candidates: List[ScrewCandidate],
        patches_per_row: int = 4,
        scale: int = 3
    ) -> Optional[np.ndarray]:
        """
        Cria uma montagem em grade exibindo os patches 32x32 de cada candidato com seu ID, classe e confiança.
        """
        if not candidates:
            return None

        patch_display_size = 32 * scale
        header_height = 26
        cell_w = patch_display_size + 14
        cell_h = patch_display_size + header_height + 14

        num_cands = len(candidates)
        cols = min(patches_per_row, num_cands)
        rows = (num_cands + cols - 1) // cols

        montage_w = cols * cell_w + 10
        montage_h = rows * cell_h + 10
        montage = np.full((montage_h, montage_w, 3), 30, dtype=np.uint8)

        for i, cand in enumerate(candidates):
            col = i % cols
            row = i // cols

            bx = 10 + col * cell_w
            by = 10 + row * cell_h

            # Patch 32x32 float [0, 1] -> uint8 [0, 255]
            patch_uint8 = (cand.patch_32x32 * 255.0).clip(0, 255).astype(np.uint8)
            patch_bgr = cv2.cvtColor(patch_uint8, cv2.COLOR_GRAY2BGR)
            patch_scaled = cv2.resize(
                patch_bgr,
                (patch_display_size, patch_display_size),
                interpolation=cv2.INTER_NEAREST
            )

            # Borda do patch
            pred_cls = cand.predicted_class
            border_color = CLASS_COLORS.get(pred_cls, (0, 255, 0)) if pred_cls else (0, 215, 255)
            cv2.rectangle(
                patch_scaled,
                (0, 0),
                (patch_display_size - 1, patch_display_size - 1),
                border_color,
                2
            )

            # Insere o patch na montagem
            py_start = by + header_height
            montage[py_start:py_start + patch_display_size, bx:bx + patch_display_size] = patch_scaled

            # Texto de cabeçalho do patch
            if pred_cls and cand.confidence is not None:
                header_text = f"#{cand.candidate_id} {pred_cls[:4]} {cand.confidence:.2f}"
            else:
                header_text = f"#{cand.candidate_id} S:{cand.combined_math_score:.2f}"

            cv2.putText(
                montage,
                header_text,
                (bx, by + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (230, 230, 230),
                1,
                cv2.LINE_AA
            )

        return montage

    @staticmethod
    def visualize_depth_map(depth_map_meters: np.ndarray) -> np.ndarray:
        """
        Gera uma representação visual colorizada em falsa-cor (Colormap Turbo/Jet) do mapa de profundidade.
        """
        valid_mask = (depth_map_meters > 0.05) & (~np.isnan(depth_map_meters))
        if not np.any(valid_mask):
            return np.zeros((depth_map_meters.shape[0], depth_map_meters.shape[1], 3), dtype=np.uint8)

        z_min = float(np.min(depth_map_meters[valid_mask]))
        z_max = float(np.max(depth_map_meters[valid_mask]))

        if abs(z_max - z_min) < 1e-4:
            depth_norm = np.zeros_like(depth_map_meters, dtype=np.uint8)
        else:
            depth_norm = np.clip((depth_map_meters - z_min) / (z_max - z_min) * 255.0, 0, 255).astype(np.uint8)

        depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_TURBO)
        depth_colored[~valid_mask] = (0, 0, 0)
        return depth_colored

    @staticmethod
    def draw_targets_3d(
        image_bgr: np.ndarray,
        targets: List[Any],
        camera_model: Any
    ) -> np.ndarray:
        """
        Desenha as anotações espaciais 3D dos alvos robóticos, incluindo vetores normais e ferramentas sugeridas.
        """
        annotated = image_bgr.copy()
        
        for target in targets:
            X, Y, Z = target.position_3d_meters
            if Z <= 0.0:
                continue

            u, v = camera_model.project(X, Y, Z)
            iu, iv = int(round(u)), int(round(v))

            cls_name = target.candidate_class.lower()
            color = CLASS_COLORS.get(cls_name, (200, 200, 200))

            # 1. Projeção do Vetor Normal da Superfície (comprimento 30mm)
            nx, ny, nz = target.surface_normal
            norm_len_m = 0.035
            u_n, v_n = camera_model.project(X + nx * norm_len_m, Y + ny * norm_len_m, Z + nz * norm_len_m)
            iu_n, iv_n = int(round(u_n)), int(round(v_n))

            # Seta do vetor normal (magenta)
            cv2.arrowedLine(annotated, (iu, iv), (iu_n, iv_n), (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)

            # 2. Marcador do centro físico 3D
            cv2.circle(annotated, (iu, iv), 4, (0, 0, 255), -1, cv2.LINE_AA)

            # 3. Caixa de informações 3D
            if target.status == "READY_FOR_DISASSEMBLY":
                tool_label = f"[{target.recommended_tool} - {target.torque_direction}]"
                pos_label = f"({X*100:.1f}, {Y*100:.1f}, {Z*100:.1f})cm"
                roll_deg = math.degrees(target.orientation_euler_rad[0])
                pitch_deg = math.degrees(target.orientation_euler_rad[1])
                yaw_deg = math.degrees(target.orientation_euler_rad[2])
                rot_label = f"Yaw:{yaw_deg:+.0f} R:{roll_deg:+.0f} P:{pitch_deg:+.0f}"
                
                lines = [
                    f"#{target.target_id} {cls_name.upper()} {tool_label}",
                    f"Pos: {pos_label}",
                    f"Rot: {rot_label}"
                ]
            else:
                lines = [f"#{target.target_id} {target.status}"]

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.38
            thickness = 1

            max_tw = 0
            total_th = 0
            line_sizes = []
            for line in lines:
                (tw, th), baseline = cv2.getTextSize(line, font, font_scale, thickness)
                line_sizes.append((tw, th, baseline))
                max_tw = max(max_tw, tw)
                total_th += th + 4

            tx = max(5, iu - max_tw // 2)
            ty = max(total_th + 10, iv - 25)

            cv2.rectangle(
                annotated,
                (tx - 4, ty - total_th - 4),
                (tx + max_tw + 4, ty + 4),
                (15, 15, 15),
                -1
            )
            cv2.rectangle(
                annotated,
                (tx - 4, ty - total_th - 4),
                (tx + max_tw + 4, ty + 4),
                color,
                1
            )

            curr_y = ty - total_th + 10
            for line in lines:
                cv2.putText(annotated, line, (tx, curr_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                curr_y += 14

        return annotated
