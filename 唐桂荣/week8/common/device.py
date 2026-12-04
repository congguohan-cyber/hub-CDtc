"""统一训练与评估的设备选择：CUDA → MPS → CPU。"""

import torch


DEVICE_CHOICES = ("auto", "cuda", "mps", "cpu")


def mps_available():
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def select_device(requested="auto"):
    """自动选可用设备；显式指定的加速设备不可用时明确报错。"""
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"未知设备 {requested!r}；可选值为 {DEVICE_CHOICES}")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 --device cuda，但当前 PyTorch 无法使用 CUDA；可改用 --device auto 或 cpu")
    if requested == "mps" and not mps_available():
        backend = getattr(torch.backends, "mps", None)
        built = bool(backend is not None and backend.is_built())
        raise RuntimeError(
            f"已指定 --device mps，但当前进程无法使用 MPS（PyTorch MPS 构建支持={built}）。"
            "请在支持 MPS 的 Mac/PyTorch 环境运行，或改用 --device auto 或 cpu"
        )
    return torch.device(requested)
