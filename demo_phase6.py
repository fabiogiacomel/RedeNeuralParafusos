"""
Demonstração Completa da Fase 6: Simulação Cinemática de Desmontagem Autônoma com UR5e e MoveIt 2.
"""

import json
import math
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

from demo_phase4 import generate_synthetic_rgbd_scene
from screw_detector import generate_disassembly_targets
from screw_disassembly_sim.screw_disassembly_sim.disassembly_executor_node import DisassemblyExecutorNode


def plot_3d_disassembly_trajectories(
    targets,
    execution_log,
    output_path: str = "output_phase6_trajectory_3d.png"
):
    """
    Plota em 3D as trajetórias completas do TCP do robô para todos os parafusos desaparafusados.
    """
    fig = plt.figure(figsize=(12, 8), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    # 1. Desenha o plano da PCB inclinada
    u_vals = np.linspace(-0.15, 0.15, 10)
    v_vals = np.linspace(-0.10, 0.10, 10)
    U, V = np.meshgrid(u_vals, v_vals)
    # Z da PCB inclinada em torno de 0.35m
    pitch_rad = math.radians(6.0)
    roll_rad = math.radians(-5.0)
    Z_plane = 0.35 + math.sin(roll_rad) * U - math.sin(pitch_rad) * V
    ax.plot_surface(U, V, Z_plane, color="green", alpha=0.35, edgecolor="darkgreen", linewidth=0.5)

    # 2. Plota os alvos detectados
    for t in targets:
        X, Y, Z = t.position_3d_meters
        if t.status == "READY_FOR_DISASSEMBLY":
            ax.scatter(X, Y, Z, color="red", s=80, marker="o", edgecolors="black", label=f"Parafuso #{t.target_id} ({t.candidate_class.upper()})")
            # Vetor normal
            nx, ny, nz = t.surface_normal
            ax.quiver(X, Y, Z, nx*0.06, ny*0.06, nz*0.06, color="magenta", linewidth=2.0, arrow_length_ratio=0.3)
        else:
            ax.scatter(X, Y, Z, color="gray", s=40, marker="x", label=f"#{t.target_id} ({t.status})")

    # 3. Plota as trajetórias do TCP registradas no log da FSM
    traj_points = []
    for step in execution_log:
        data = step.get("data")
        if isinstance(data, dict):
            if "position" in data:
                traj_points.append(data["position"])
            elif "waypoints" in data:
                for wp in data["waypoints"]:
                    traj_points.append(wp["position"])

    if traj_points:
        traj_arr = np.array(traj_points)
        ax.plot(traj_arr[:, 0], traj_arr[:, 1], traj_arr[:, 2], color="blue", linestyle="--", linewidth=2.0, marker=".", markersize=6, label="Trajetória do TCP (UR5e)")

    ax.set_xlabel("X (metros)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Y (metros)", fontsize=11, fontweight="bold")
    ax.set_zlabel("Z (metros)", fontsize=11, fontweight="bold")
    ax.set_title("Célula Robótica UR5e: Trajetória 3D de Desaparafusamento Autônomo (MoveIt 2)", fontsize=13, fontweight="bold")
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[+] Gráfico de trajetórias 3D salvo em: '{output_path}'")


def main():
    print("=" * 115)
    print("  FASE 6: SIMULAÇÃO FÍSICA EM GAZEBO, MOVEIT 2 E CONTROLE CINEMÁTICO DE DESMONTAGEM (UR5e)")
    print("=" * 115)

    weights_path = "weights/best_screw_pose_classifier.pth"
    if not os.path.exists(weights_path):
        print(f"[!] Pesos não encontrados em '{weights_path}'. Execute 'python train_pose.py' primeiro.")
        return

    # 1. Gerar cena RGB-D sintética da bancada com PCB inclinada
    print("\n[1/4] Inicializando cena virtual da célula de trabalho com câmera RGB-D...")
    rgb_image, depth_map, camera_model = generate_synthetic_rgbd_scene(
        width=800,
        height=600,
        base_depth_m=0.35,
        pitch_deg=6.0,
        roll_deg=-5.0,
        depth_noise_std_m=0.0015
    )

    # 2. Executar pipeline de visão completa (Camadas 1 a 4)
    print("\n[2/4] Executando Percepção 3D (Filtro Geométrico + Classificação + Pose 3D)...")
    targets = generate_disassembly_targets(
        image_input=rgb_image,
        depth_map_meters=depth_map,
        camera_model=camera_model,
        weights_path=weights_path,
        uncertainty_threshold=0.60
    )
    ready_targets = [t for t in targets if t.status == "READY_FOR_DISASSEMBLY"]
    print(f"      -> Alvos identificados: {len(targets)} total ({len(ready_targets)} parafusos prontos para remoção).")

    # 3. Executar máquina de estados do Orquestrador de Desmontagem (MoveIt 2)
    print("\n[3/4] Executando Máquina de Estados de Desaparafusamento (MoveIt 2 / UR5e)...")
    executor = DisassemblyExecutorNode()
    executor.load_targets(targets)
    disassembly_summary = executor.run_disassembly_cycle()

    # 4. Gerar relatórios e gráficos 3D da trajetória
    print("\n[4/4] Gerando artefatos visuais e relatório de execução cinemática...")
    
    # Exportação JSON do relatório de desmontagem
    report_path = "output_phase6_disassembly_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(disassembly_summary, f, indent=2)
    print(f"      -> Relatório de desmontagem salvo: '{report_path}'")

    # Gráfico 3D das trajetórias do TCP
    plot_3d_disassembly_trajectories(
        targets=targets,
        execution_log=disassembly_summary["log"],
        output_path="output_phase6_trajectory_3d.png"
    )

    print("\n" + "=" * 115)
    print(f"  RESULTADO FINAL DO CICLO DE DESMONTAGEM:")
    print(f"  * Status: {disassembly_summary['status']}")
    print(f"  * Total de Parafusos Removidos: {disassembly_summary['total_screws_removed']}")
    print(f"  * IDs Desaparafusados: {disassembly_summary['removed_ids']}")
    print(f"  * Tempo Total de Execução: {disassembly_summary['total_execution_time_s']}s")
    print(f"  * Total de Passos Cinemáticos Executados: {disassembly_summary['steps_count']}")
    print("=" * 115)
    print("\n[OK] Pipeline Fase 6 (Simulação Física e Controle MoveIt 2) concluida com exito!\n")


if __name__ == "__main__":
    main()
