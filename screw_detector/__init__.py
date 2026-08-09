"""
Screw Detector: Filtro Geométrico, Classificador Híbrido, Estimação de Pose 2D e Target Robótico 3D (RGB-D) para Lixo Eletrônico.
"""

from .config import DetectorConfig
from .models import ScrewCandidate
from .preprocessor import ImagePreprocessor, PreprocessedImage
from .geometry import CircularGeometryFilter, RawCandidate
from .features import FeatureExtractor, normalize_feature_vector
from .patch_extractor import PatchExtractor
from .visualizer import CandidateVisualizer, CLASS_COLORS
from .detector import ScrewCandidateDetector, detect_candidates
from .dataset_generator import ScrewDataset, ScrewDatasetGenerator, CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS
from .models_nn import ScrewClassifierNet, ScrewPoseAndClassNet, create_model
from .pose_estimator import (
    vector_to_angle_deg,
    angle_deg_to_vector,
    canonicalize_angle,
    angular_distance_with_symmetry,
    estimate_screw_dimensions
)
from .classifier_integration import (
    ScrewClassifierInference,
    detect_and_classify_screws,
    detect_and_estimate_screw_pose
)
from .onnx_exporter import export_to_onnx
from .camera_model import PinholeCameraModel
from .tool_selector import select_tool, pixel_to_mm
from .models_robot import ScrewDisassemblyTarget, euler_to_quaternion
from .robot_pipeline import generate_disassembly_targets

__all__ = [
    "DetectorConfig",
    "ScrewCandidate",
    "ImagePreprocessor",
    "PreprocessedImage",
    "CircularGeometryFilter",
    "RawCandidate",
    "FeatureExtractor",
    "normalize_feature_vector",
    "PatchExtractor",
    "CandidateVisualizer",
    "CLASS_COLORS",
    "ScrewCandidateDetector",
    "detect_candidates",
    "ScrewDataset",
    "ScrewDatasetGenerator",
    "CLASS_NAMES",
    "CLASS_TO_IDX",
    "IDX_TO_CLASS",
    "ScrewClassifierNet",
    "ScrewPoseAndClassNet",
    "create_model",
    "vector_to_angle_deg",
    "angle_deg_to_vector",
    "canonicalize_angle",
    "angular_distance_with_symmetry",
    "estimate_screw_dimensions",
    "ScrewClassifierInference",
    "detect_and_classify_screws",
    "detect_and_estimate_screw_pose",
    "export_to_onnx",
    "PinholeCameraModel",
    "select_tool",
    "pixel_to_mm",
    "ScrewDisassemblyTarget",
    "euler_to_quaternion",
    "generate_disassembly_targets",
]
