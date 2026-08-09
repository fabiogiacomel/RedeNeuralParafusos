"""
Testes unitários para o módulo tool_selector (conversão métrica e seleção de ferramenta de desparafusamento).
"""

import math
import pytest

from screw_detector.tool_selector import pixel_to_mm, select_tool


def test_pixel_to_mm_conversion():
    """Valida a conversão dimensional de pixels para milímetros com base na profundidade."""
    # Se f=600px, Z=0.30m (300mm), tamanho=20px -> (20 * 0.30 / 600) * 1000 = 10.0mm
    size_mm = pixel_to_mm(size_px=20.0, depth_m=0.30, f_mean=600.0)
    assert math.isclose(size_mm, 10.0, abs_tol=1e-4)

    # Profundidade zero
    assert pixel_to_mm(size_px=20.0, depth_m=0.0, f_mean=600.0) == 0.0


def test_tool_selection_phillips():
    """Valida seleção de pontas Phillips (PH1 vs PH2)."""
    tool_small, torque = select_tool("phillips", inner_drive_size_mm=2.8)
    assert tool_small == "PH1"
    assert torque == "CCW"

    tool_large, torque = select_tool("PHILLIPS", inner_drive_size_mm=4.2)
    assert tool_large == "PH2"
    assert torque == "CCW"


def test_tool_selection_torx():
    """Valida seleção de pontas Torx (T5, T6, T8, T10)."""
    assert select_tool("torx", 1.5)[0] == "T5"
    assert select_tool("torx", 2.0)[0] == "T6"
    assert select_tool("torx", 2.5)[0] == "T8"
    assert select_tool("torx", 3.2)[0] == "T10"


def test_tool_selection_fenda_and_allen():
    """Valida seleção de pontas de Fenda (SL3, SL4) e Allen (H2, H2.5)."""
    assert select_tool("fenda", 2.5)[0] == "SL3"
    assert select_tool("fenda", 3.8)[0] == "SL4"

    assert select_tool("allen", 1.8)[0] == "H2"
    assert select_tool("allen", 2.4)[0] == "H2.5"


def test_tool_selection_non_screw_and_uncertain():
    """Valida que não-parafusos não recebem ferramenta mecânica."""
    tool_ns, torque_ns = select_tool("non_screw", 5.0)
    assert tool_ns == "NONE"
    assert torque_ns == "NONE"

    tool_unc, torque_unc = select_tool("uncertain", 5.0)
    assert tool_unc == "NONE"
    assert torque_unc == "NONE"
