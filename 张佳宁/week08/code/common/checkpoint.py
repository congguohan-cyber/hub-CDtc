"""保存训练 checkpoint。"""

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import torch


def save_checkpoint(checkpoint: dict, path: Path) -> Path:
    # 传入文件对象，绕过 PyTorch 对 Windows 路径的 ASCII 检查。
    stream = NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f"{path.stem}_epoch{checkpoint['epoch']}_",
        suffix=".pt", delete=False,
    )
    temp_path = Path(stream.name)
    try:
        with stream:
            torch.save(checkpoint, stream)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    for delay in (0.1, 0.3, 1.0, 0):
        try:
            temp_path.replace(path)
            return path
        except PermissionError as exc:
            # Windows 可能暂时禁止替换被占用的文件。
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            if delay == 0:
                print(f"  无法替换 {path.name}，本轮权重已保存在 {temp_path}")
                return temp_path
            sleep(delay)
