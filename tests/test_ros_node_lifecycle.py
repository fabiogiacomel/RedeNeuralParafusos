"""
Testes unitários para o nó gerenciável ScrewDetectorLifecycleNode.
"""

import numpy as np
import pytest

from demo import generate_e_waste_pcb_sample
from screw_detector_ros.screw_detector_ros.screw_detector_node import (
    ScrewDetectorLifecycleNode,
    State,
    TransitionCallbackReturn
)


def test_lifecycle_node_state_transitions():
    """Valida as transições de estado do LifecycleNode (Configure -> Activate -> Deactivate -> Cleanup)."""
    node = ScrewDetectorLifecycleNode("test_screw_detector_node")

    # 1. on_configure: Unconfigured -> Inactive
    unconfigured_state = State(1, "unconfigured")
    res_conf = node.on_configure(unconfigured_state)
    assert res_conf == TransitionCallbackReturn.SUCCESS

    # 2. on_activate: Inactive -> Active
    inactive_state = State(2, "inactive")
    res_act = node.on_activate(inactive_state)
    assert res_act == TransitionCallbackReturn.SUCCESS

    # 3. on_deactivate: Active -> Inactive
    active_state = State(3, "active")
    res_deact = node.on_deactivate(active_state)
    assert res_deact == TransitionCallbackReturn.SUCCESS

    # 4. on_cleanup: Inactive -> Unconfigured
    res_clean = node.on_cleanup(inactive_state)
    assert res_clean == TransitionCallbackReturn.SUCCESS


def test_lifecycle_node_process_inspection():
    """Valida a execução de process_inspection no nó gerenciável com imagens sintéticas."""
    node = ScrewDetectorLifecycleNode("test_inspection_node")
    node.on_configure(State(1, "unconfigured"))

    rgb_img = generate_e_waste_pcb_sample(width=800, height=600)
    depth_map = (np.ones((600, 800), dtype=np.float32) * 0.35)

    targets = node.process_inspection(rgb_img, depth_map)
    assert isinstance(targets, list)
    assert len(targets) > 0
    assert any(t.status == "READY_FOR_DISASSEMBLY" for t in targets)
