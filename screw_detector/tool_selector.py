"""
Módulo de Seleção de Ferramental Mecânico e Sentido de Torque de Desmontagem.
"""

from typing import Tuple


def pixel_to_mm(size_px: float, depth_m: float, f_mean: float) -> float:
    """
    Converte uma dimensão de pixels na imagem para milímetros reais no espaço 3D.
    
    Args:
        size_px: Tamanho em pixels.
        depth_m: Profundidade Z do objeto em metros.
        f_mean: Distância focal média em pixels.
        
    Returns:
        float: Tamanho físico em milímetros (mm).
    """
    if f_mean <= 0.0 or depth_m <= 0.0:
        return 0.0
    return float((size_px * depth_m / f_mean) * 1000.0)


def select_tool(screw_class: str, inner_drive_size_mm: float) -> Tuple[str, str]:
    """
    Mapeia a classe do parafuso e a dimensão real do encaixe (mm) para a ferramenta mecânica
    e o sentido de rotação de desparafusamento.
    
    Args:
        screw_class: Nome da classe ("phillips", "torx", "fenda", "allen", "non_screw", "uncertain").
        inner_drive_size_mm: Tamanho físico do encaixe da chave em milímetros.
        
    Returns:
        Tuple[recommended_tool, torque_direction]:
        recommended_tool: Código da ponta ("PH1", "PH2", "T5", "T8", "SL3", "H2", "NONE", etc.)
        torque_direction: Sentido de giro ("CCW" para extração, "NONE" para não-parafuso).
    """
    cls_lower = screw_class.lower()
    torque_dir = "CCW"

    if cls_lower == "phillips":
        if inner_drive_size_mm < 3.5:
            tool = "PH1"
        else:
            tool = "PH2"

    elif cls_lower == "torx":
        if inner_drive_size_mm < 1.8:
            tool = "T5"
        elif inner_drive_size_mm < 2.2:
            tool = "T6"
        elif inner_drive_size_mm < 2.8:
            tool = "T8"
        else:
            tool = "T10"

    elif cls_lower == "fenda":
        if inner_drive_size_mm < 3.2:
            tool = "SL3"
        else:
            tool = "SL4"

    elif cls_lower == "allen":
        if inner_drive_size_mm < 2.2:
            tool = "H2"
        else:
            tool = "H2.5"

    else:
        tool = "NONE"
        torque_dir = "NONE"

    return tool, torque_dir
