"""
Shared ONNX Runtime session builder for CPU, CUDA, and TensorRT execution.
"""

from pathlib import Path
from typing import Any, List, Tuple, Union
import onnxruntime as ort


def resolve_ort_providers(device: str = "cpu", device_id: int = 0) -> List[Any]:
    """Builds ordered ONNX Runtime ExecutionProvider list for the target device."""
    dev = device.lower()
    if dev == "cuda":
        return [
            ("CUDAExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
    if dev == "tensorrt":
        return [
            "TensorrtExecutionProvider",
            ("CUDAExecutionProvider", {"device_id": device_id}),
            "CPUExecutionProvider",
        ]
    return ["CPUExecutionProvider"]


def create_ort_session(
    model_path: Union[str, Path],
    device: str = "cpu",
    device_id: int = 0,
) -> Tuple[ort.InferenceSession, str]:
    """Creates an optimized ONNX Runtime session and returns (session, input_name)."""
    providers = resolve_ort_providers(device=device, device_id=device_id)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    input_name = session.get_inputs()[0].name
    return session, input_name
