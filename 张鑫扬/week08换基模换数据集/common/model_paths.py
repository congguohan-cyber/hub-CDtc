"""
预训练模型路径解析（离线课堂：模型放本地，脚本自动找）

教学重点 / 为什么需要这个模块：
  学生把项目放在不同深度的目录里（例如 <项目>/biencoder/train.py 与
  <项目>/eval/eval_same_subset.py），脚本所在目录到 pretrain_models/ 的层级
  不一定相同。任何写死的 "../../pretrain_models" 都可能在某个位置失效。
  正确做法：从脚本所在目录开始**向上逐级查找** pretrain_models/<模型名>。

  目录里必须有真实权重文件（*.safetensors / pytorch_model.bin）才算命中，
  避免拿到半下载的空目录——这是「本地模型 + 离线课堂」项目最常见的坑。

使用方式（脚本里先 sys.path.insert 到项目根，再）：
  from common.model_paths import resolve_model_path, BERT_MODEL_DIR
  BERT_PATH = resolve_model_path(BERT_MODEL_DIR)   # → .../pretrain_models/chinese-roberta-wwm-ext

模型从哪来：
  1. 本地 pretrain_models/ 目录（换基模作业为 chinese-roberta-wwm-ext，放到项目根或任意上层）；
  2. 本地没有时回退到 HuggingFace id（hfl/chinese-roberta-wwm-ext）自动下载。
"""

import os
from pathlib import Path

# ── 换基模作业：bert-base-chinese → chinese-roberta-wwm-ext ──────────────────
# RoBERTa-wwm-ext 与 BERT 同构（BertConfig/BertModel/BertTokenizer 可直接加载），
# 但预训练时用全词掩码（WWM），中文语义表示通常优于原版 BERT。
BERT_MODEL_DIR = "chinese-roberta-wwm-ext"  # 本地目录名；biencoder/、crossencoder/、eval/、service/ 使用
HF_MODEL_ID = "hfl/chinese-roberta-wwm-ext"  # 本地没有时回退到的 HuggingFace 模型 id（自动下载）

# 国内课堂环境直连 huggingface.co 常失败，默认走镜像；已设置过的用户配置不被覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

PRETRAIN_DIR_NAME = "pretrain_models"


def _is_model_dir(path: Path) -> bool:
    """目录里必须有真实权重文件才算模型（避免拿到半下载的空目录）"""
    if not path.is_dir():
        return False
    if any(path.glob("*.safetensors")):
        return True
    return (path / "pytorch_model.bin").exists()


def candidate_paths(dir_name: str, extra_roots: list[Path] | None = None) -> list[Path]:
    """列出所有候选路径（供 resolve_model_path 使用，也便于报错时展示）"""
    here = Path(__file__).resolve()
    candidates: list[Path] = []

    for root in (extra_roots or []):
        candidates.append(Path(root) / dir_name)

    # 项目内 models/
    for parent in here.parents:
        candidates.append(parent / "models" / dir_name)
        if (parent / "README.md").exists() or (parent / "requirements.txt").exists():
            break

    # 向上逐级查找 pretrain_models/
    for parent in here.parents:
        candidates.append(parent / PRETRAIN_DIR_NAME / dir_name)

    return candidates


def resolve_model_path(dir_name: str = BERT_MODEL_DIR,
                       extra_roots: list[Path] | None = None) -> Path | str:
    """
    按优先级定位本地模型目录：
      1. 调用方显式给的目录（extra_roots）
      2. 项目内 models/<dir_name>
      3. 向上逐级查找 pretrain_models/<dir_name>
      4. 本地都没有 → 返回 HF 模型 id（transformers 会自动下载到缓存）。
         课堂离线环境建议提前把模型放到 pretrain_models/ 下。
    """
    for path in candidate_paths(dir_name, extra_roots):
        if _is_model_dir(path):
            return path

    print(f"[model_paths] 本地未找到 {dir_name}，回退到 HuggingFace 自动下载：{HF_MODEL_ID}\n"
          f"  已尝试的路径：\n  " + "\n  ".join(str(c) for c in candidate_paths(dir_name, extra_roots)) + "\n"
          f"  （离线环境可把 {HF_MODEL_ID} 放到 {PRETRAIN_DIR_NAME}/{dir_name}/）")
    return HF_MODEL_ID


if __name__ == "__main__":
    print(f"{BERT_MODEL_DIR:<18} -> {resolve_model_path(BERT_MODEL_DIR)}")
