"""Score one sentence pair with a saved homework checkpoint."""  # 用已训练的最佳权重对单个句对打分。

import argparse  # 解析命令行里的权重位置、基模和两句话。
import json  # 把推理结果编码为 JSON 输出。
from pathlib import Path  # 把命令行提供的权重文件位置转换为路径对象。

import torch  # 用于读权重、设置 CPU 线程和进入推理模式。

from model import PairCollator, build_model, model_scores, resolve_base  # 复用训练时的分词方式、结构和分数转换。


def main():  # 组织一条句对的加载、编码、预测和输出。
    parser = argparse.ArgumentParser(description=__doc__)  # 创建命令行解析器，并把模块说明作为帮助文字。
    parser.add_argument("--checkpoint", type=Path, required=True)  # 要求指定已训练的 checkpoint 路径。
    parser.add_argument("--base", help="override the saved backbone name with a local directory")  # 可覆盖 checkpoint 记录的基模名，用于从其他位置读取配置和词表。
    parser.add_argument("sentence1")  # 定义第一条待比较文本。
    parser.add_argument("sentence2")  # 定义第二条待比较文本。
    args = parser.parse_args()  # 收集并校验命令行参数。
    torch.set_num_threads(4)  # 限制本次推理使用的 CPU 线程数。
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)  # 在 CPU 上读取权重和元数据，使用 torch 的权重加载模式。
    kind = checkpoint["kind"]  # 读取权重对应的模型类型，决定用双塔还是交互结构。
    base = resolve_base(args.base or checkpoint["base"])  # 优先用手动指定的基模路径，否则用权重记录的名称。
    collate = PairCollator(kind, base, checkpoint["token_limit"])  # 沿用训练时的模型类型、分词器和长度上限。
    batches, _ = collate([(args.sentence1, args.sentence2, 0)])  # 组装一个句对；占位标签 0 只用于匹配批处理接口，推理时忽略。
    model = build_model(kind, base, checkpoint["layers"], pretrained=False)  # 只构建对应层数的模型结构，随后载入训练后的参数。
    model.load_state_dict(checkpoint["state"])  # 将 checkpoint 的参数填入新建模型。
    model.eval()  # 切换为评估模式，停用 Dropout。
    with torch.inference_mode():  # 不跟踪梯度，减少推理开销。
        score = model_scores(kind, model(*batches)).item()  # 生成单个句对的模型分数，并转换为 Python 数值。
    threshold = checkpoint["threshold"]  # 使用保存的训练验证阈值。
    print(json.dumps({"kind": kind, "score": score, "threshold": threshold, "prediction": int(score >= threshold)}))  # 输出模型类型、分数、阈值和 0/1 预测，便于脚本读取。


if __name__ == "__main__":  # 只有直接执行此文件时才启动推理。
    main()  # 调用单句对推理入口。
