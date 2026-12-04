"""Train one model and report LCQMC and AFQMC holdout metrics."""  # 训练一种句对匹配模型，并输出 LCQMC 和 AFQMC 留出集指标。

import argparse  # 用于解析训练参数和检查参数范围。
import json  # 用于写实验配置、指标和逐条预测。
from pathlib import Path  # 用路径对象管理实验输出目录。
from time import perf_counter  # 提供单调计时器，用于记录训练耗时。

import numpy as np  # 用于收集预测数组和生成候选阈值。
import torch  # 提供张量、梯度、优化器和 checkpoint 接口。
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score  # 导入准确率、混淆矩阵以及 F1、精确率和召回率的计算函数。
from torch.nn import functional as F  # 提供 CrossEncoder 的交叉熵损失。
from torch.utils.data import DataLoader  # 负责将样本按批次送入模型。

from dataset import prepare_splits  # 复用两种模型共用的数据拆分和审核规则。
from model import DEFAULT_BASE, PairCollator, build_model, model_scores, resolve_base  # 引入基模查找、批量分词、模型构建和打分函数。


def write_json(path, payload):  # 将结构化的实验信息写到指定 JSON 文件。
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 用缩进提高可读性，并以 UTF-8 保留中文原文。


def make_loader(rows, collate, batch_size, seed, shuffle=False):  # 创建可复现的批次读取器。
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,  # 设置批大小和拼批函数，由调用方决定是否打乱。
                      generator=torch.Generator().manual_seed(seed))  # 固定随机生成器，确保训练集的打乱顺序可复现。


def move_batches(batches, device):  # 将分词后的一组或两组张量移动到模型所在设备。
    return [{name: tensor.to(device) for name, tensor in batch.items()} for batch in batches]  # 逐组移动 input_ids、attention_mask 等张量，同时保留原有字段名。


def train_epoch(model, kind, loader, optimizer, device, epoch):  # 在训练集上走一轮前向、反向和参数更新。
    model.train()  # 开启训练行为，例如让 Dropout 生效。
    total = 0.0  # 按样本累加损失，用于计算整轮平均。
    for step, (batches, labels) in enumerate(loader, 1):  # 从 1 开始计步，并取出批次输入和对应标签。
        optimizer.zero_grad(set_to_none=True)  # 清除上一步留下的梯度，避免无意累积。
        output = model(*move_batches(batches, device))  # 用 * 展开批次：双塔接收两组张量，交互模型接收一组。
        labels = labels.to(device)  # 将标签移动到与模型输出相同的设备。
        if kind == "bi":  # BiEncoder 的输出是形状为 [B] 的余弦分数。
            # 直接对归一化后的点积写出 CosineEmbeddingLoss 的两项。
            positive = 1 - output  # 对正例用 1 减余弦，鼓励同义句分数趋近于 1。
            negative = (output - 0.3).clamp(min=0)  # 对负例只惩罚超过 0.3 的部分，已经足够远的负例损失为 0。
            loss = torch.where(labels == 1, positive, negative).mean()  # 按 0/1 标签选择每条的损失，再在批次内取平均。
        else:  # CrossEncoder 的输出是 [B, 2] 的分类 logits。
            loss = F.cross_entropy(output, labels)  # 用未归一化 logits 和类别整数直接计算交叉熵。
        loss.backward()  # 反向传播，求可训练参数的梯度。
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 将整个模型的梯度范数限制在 1.0，减小突然的大更新。
        optimizer.step()  # 用 AdamW 根据当前梯度更新可训练参数。
        total += loss.item() * len(labels)  # 将批均值乘以实际批大小，避免最后一个小批权重过大。
        if step % 20 == 0 or step == len(loader):  # 每 20 步和每轮最后一步打印一次。
            print(f"epoch {epoch} step {step}/{len(loader)} loss={loss.item():.4f}", flush=True)  # 立即刷新进度，长时间运行时也能看到训练状态。
    return total / len(loader.dataset)  # 按本轮总样本数计算平均训练损失。


@torch.inference_mode()  # 执行打分时停用梯度追踪，减少显存和计算开销。
def score_loader(model, kind, loader, device):  # 按批收集模型分数和真实标签，用于验证或测试。
    model.eval()  # 关闭 Dropout，使评估行为固定。
    scores, labels = [], []  # 两个列表按相同顺序保存分数和标签。
    for batches, target in loader:  # 顺序遍历验证或测试读取器。
        scores.extend(model_scores(kind, model(*move_batches(batches, device))).cpu().tolist())  # 转成每条一个分数，再移到 CPU 加入列表。
        labels.extend(target.tolist())  # 把对应标签按原顺序加入列表。
    return np.array(scores), np.array(labels)  # 返回两个 NumPy 数组，方便扫阈值和计算指标。


def classify(scores, threshold):  # 将模型连续分数转换成二分类结果。
    return (scores >= threshold).astype(int)  # 达到阈值记为 1，否则为 0。


def calibrate(scores, labels):  # 使用 LCQMC 验证集标定 BiEncoder 阈值。
    # 当 Macro-F1 相同时优先选更高的阈值，使判正更严格。
    return float(max(np.linspace(-1, 1, 201), key=lambda cutoff: (  # 在余弦合法范围 [-1, 1] 内均匀取 201 个候选值。
        f1_score(labels, classify(scores, cutoff), average="macro", zero_division=0), cutoff  # 每个候选先比较 Macro-F1，同分再比较候选阈值。
    )))  # 结束阈值搜索，并把结果转换为普通浮点数。


def metrics(scores, labels, threshold):  # 对给定分数、标签和固定阈值计算评估指标。
    predicted = classify(scores, threshold)  # 使用统一的阈值规则产生预测类别。
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel().tolist()  # 固定负类在前正类在后，展开混淆矩阵为 TN、FP、FN、TP。
    return {  # 将指标和计数打包，供报告与输出文件复用。
        "accuracy": accuracy_score(labels, predicted),  # 正确预测数占全部样本的比例。
        "macro_f1": f1_score(labels, predicted, average="macro", zero_division=0),  # 两个类别各算 F1，再按类别等权平均。
        "weighted_f1": f1_score(labels, predicted, average="weighted", zero_division=0),  # 两个类别各算 F1，再按真实类别数量加权。
        "positive_f1": f1_score(labels, predicted, zero_division=0),  # 把标签 1 当正例，计算正例 F1。
        "positive_precision": precision_score(labels, predicted, zero_division=0),  # 所有预测为相似的句对中，实际相似的比例。
        "positive_recall": recall_score(labels, predicted, zero_division=0),  # 所有实际相似的句对中，被找出来的比例。
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,  # 同时保留混淆矩阵，便于量化误报与漏报。
    }  # 返回完整指标字典。


def save_predictions(path, rows, scores, threshold):  # 保存留出集逐条预测，方便复核指标和查看错例。
    with path.open("w", encoding="utf-8") as output:  # 用 UTF-8 写入 JSONL 文件。
        for (a, b, label), score, pred in zip(rows, scores.tolist(), classify(scores, threshold).tolist(), strict=True):  # 严格对齐三路序列，长度不一致时立即报错。
            row = {"sentence1": a, "sentence2": b, "label": label, "score": score, "prediction": pred}  # 把原句、真值、模型分数和阈值判定放在同一行。
            output.write(json.dumps(row, ensure_ascii=False) + "\n")  # 写入一个 JSON 对象并换行。


def parse_args():  # 定义训练命令行参数与基本约束。
    parser = argparse.ArgumentParser(description=__doc__)  # 创建解析器，向用户提供模块说明。
    parser.add_argument("--kind", required=True, choices=["bi", "cross"])  # 必须在 BiEncoder 和 CrossEncoder 中二选一。
    parser.add_argument("--base", default=DEFAULT_BASE, help="local BERT-compatible folder or shared model name")  # 指定本地基模路径或模型目录名，默认使用随作业附带的基模。
    parser.add_argument("--output", type=Path, required=True, help="new experiment directory")  # 每次训练指定一个新的输出目录。
    parser.add_argument("--layers", type=int, default=3)  # 默认取前 3 个 Transformer 层，缩短 CPU 训练时间。
    parser.add_argument("--epochs", type=int, default=2)  # 默认对全部训练样本迭代两轮。
    parser.add_argument("--batch-size", type=int, default=32)  # 默认每批处理 32 个句对。
    parser.add_argument("--max-length", type=int, default=40, help="single-text cap; CrossEncoder uses twice this cap")  # 配置单句 token 上限，交互模型的句对上限取其两倍。
    parser.add_argument("--train-limit", type=int, default=2048)  # 默认清洗后分层抽取 2048 个训练句对。
    parser.add_argument("--validation-limit", type=int, default=800)  # 默认取 800 个 LCQMC 验证句对。
    parser.add_argument("--test-limit", type=int, default=2000)  # 默认取 2000 个 LCQMC 域内测试句对。
    parser.add_argument("--afqmc-limit", type=int, default=0, help="0 keeps all cleaned rows")  # 默认保留清洗后的全部 AFQMC 跨域样本。
    parser.add_argument("--learning-rate", type=float, default=5e-5)  # 设置 AdamW 更新可训练参数的学习率。
    parser.add_argument("--threads", type=int, default=6)  # 设置本进程的 CPU 线程数。
    parser.add_argument("--seed", type=int, default=42)  # 统一控制抽样、打乱和模型随机初始化。
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")  # 默认使用 CPU，兼容显式指定 CUDA。
    args = parser.parse_args()  # 解析用户实际传入的参数。
    limits = [args.train_limit, args.validation_limit, args.test_limit, args.afqmc_limit]  # 汇总四个样本上限，便于集中检查。
    if min(limits) < 0 or 1 in limits or min(args.epochs, args.batch_size, args.threads) < 1 or args.max_length < 3:  # 样本上限允许 0，禁用负数及无法同时包含两类的 1；同时检查训练预算和长度。
        parser.error("invalid limits, training budget or max length")  # 提示参数无效并停止。
    if args.learning_rate <= 0:  # 只接受正学习率。
        parser.error("learning rate must be positive")  # 不让无效学习率进入优化器。
    return args  # 返回校验后的训练配置。


def main():  # 组织从拆分数据到写出留出集结果的完整实验。
    args = parse_args()  # 读取用户的训练参数。
    torch.set_num_threads(args.threads)  # 设置 PyTorch CPU 并行线程。
    torch.manual_seed(args.seed)  # 固定 PyTorch 的随机源，用于初始化和训练。
    device = torch.device(args.device)  # 将字符串设备名转换成 PyTorch 设备对象。
    if device.type == "cuda" and not torch.cuda.is_available():  # 显式要求 CUDA 时，先检查当前环境是否支持。
        raise RuntimeError("CUDA is unavailable in this PyTorch environment")  # 对不可用的 CUDA 请求报错，避免悄悄改用 CPU。
    base = resolve_base(args.base)  # 找到本地基模路径。
    limits = {name: getattr(args, name + "_limit") for name in ("train", "validation", "test", "afqmc")}  # 将四个 limit 参数按数据拆分名组织成字典。
    splits, audit = prepare_splits(limits, args.seed)  # 清洗、分层采样，并收集每个拆分的审计数据。
    args.output.mkdir(parents=True, exist_ok=False)  # 创建新实验目录，已有同名目录时停止以保留旧实验。
    metadata = {  # 整理加载 checkpoint 时必须知道的模型信息。
        "kind": args.kind, "base": base.name, "layers": args.layers,  # 保存架构、基模目录名和骨干层数。
        "token_limit": args.max_length * (2 if args.kind == "cross" else 1),  # 双塔采用单句 token 上限；交互模型要为拼接句对预留两倍长度。
    }  # 结束元数据定义。
    configs = {key: value for key, value in vars(args).items() if key not in ("output", "base")}  # 整理训练参数，排除不需要直接序列化的输出路径和基模输入路径。
    write_json(args.output / "data-audit.json", audit)  # 保存数据清洗和抽样统计。
    write_json(args.output / "config.json", {**configs, **metadata, "freeze_embeddings": True})  # 保存实际训练配置，并标记 embedding 冻结策略。
    collate = PairCollator(args.kind, base, metadata["token_limit"])  # 建立适配当前基模与架构的批次转换器。
    loaders = {  # 为所有数据拆分分别创建批次读取器。
        name: make_loader(rows, collate, args.batch_size, args.seed, shuffle=(name == "train"))  # 只打乱训练样本，其余数据保留顺序以便和逐条输出对齐。
        for name, rows in splits.items()  # 依次把每个拆分的样本送给对应读取器。
    }  # 完成拆分名到读取器的映射。
    model = build_model(args.kind, base, args.layers).to(device)  # 从预训练权重构建模型并移动到训练设备。
    model.bert.embeddings.requires_grad_(False)  # 禁止 embedding 参数求梯度，保留已有词、位置和类型表示。
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)  # AdamW 只接收可训练参数，包括保留的 Transformer 层和交互分类头。
    print(f"{args.kind} / {base.name} / {args.layers} layers / {device} / train={len(splits['train'])}", flush=True)  # 显示实际模型、基模、层数、设备和训练规模，方便核对。
    started = perf_counter()  # 记录训练阶段开始的时间。
    checkpoint_path = args.output / "best.pt"  # 指定当前实验的最佳权重文件。
    best, history = None, []  # 初始化最佳验证记录和每轮历史。
    for epoch in range(1, args.epochs + 1):  # 从第 1 轮开始，执行指定轮数。
        loss = train_epoch(model, args.kind, loaders["train"], optimizer, device, epoch)  # 在训练集上更新一轮参数，并得到平均损失。
        scores, labels = score_loader(model, args.kind, loaders["validation"], device)  # 用更新后的模型对 LCQMC 验证集打分。
        threshold = calibrate(scores, labels) if args.kind == "bi" else 0.5  # 双塔在验证集扫阈值；交互模型用固定的正类判定点 0.5。
        record = {"epoch": epoch, "train_loss": loss, "threshold": threshold, **metrics(scores, labels, threshold)}  # 汇总本轮损失、阈值及全部验证指标。
        history.append(record)  # 把当前轮数据加入实验历史。
        print(f"epoch {epoch} validation macro_f1={record['macro_f1']:.4f} threshold={threshold:.2f}", flush=True)  # 输出用于选择权重的 Macro-F1 和对应阈值。
        if best is None or record["macro_f1"] > best["macro_f1"]:  # 首轮必保存，后续只在验证 Macro-F1 严格提高时替换。
            best = record  # 更新最佳验证记录。
            torch.save({**metadata, "threshold": threshold, "state": model.state_dict()}, checkpoint_path)  # 一并保存模型参数和该轮阈值，便于后续复现。
        write_json(args.output / "history.json", history)  # 每轮写出完整训练历史。
    training_seconds = perf_counter() - started  # 记录总训练耗时，包括每轮验证和保存时间。
    del optimizer  # 测试阶段只做前向，释放优化器及其状态。
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)  # 从 CPU 读回保存的最佳 checkpoint。
    model.load_state_dict(checkpoint["state"])  # 将最佳轮的参数恢复到当前模型。
    threshold = checkpoint["threshold"]  # 恢复与这份权重配套的验证集阈值。
    del checkpoint  # 释放额外加载进内存的 checkpoint 对象。

    results = {"validation": best}  # 保存已经完成的最佳 LCQMC 验证结果。
    for name in ("test", "afqmc"):  # 依次评估 LCQMC 域内测试与 AFQMC 跨域测试。
        scores, labels = score_loader(model, args.kind, loaders[name], device)  # 对当前留出集打分，不参与参数训练。
        results[name] = metrics(scores, labels, threshold)  # 使用同一份保存的阈值计算域内或跨域指标。
        save_predictions(args.output / f"{name}-predictions.jsonl", splits[name], scores, threshold)  # 保存当前留出集的逐条分数和判定，便于错例分析。
        print(f"{name} macro_f1={results[name]['macro_f1']:.4f} positive_f1={results[name]['positive_f1']:.4f}", flush=True)  # 打印当前评测集的 Macro-F1 和正例 F1。
    write_json(args.output / "metrics.json", {  # 写出可供实验报告引用的汇总文件。
        **metadata, "threshold": threshold, "best_epoch": best["epoch"],  # 记录架构信息、固定阈值和最佳轮数。
        "training_seconds": training_seconds, **results,  # 记下训练耗时，以及验证、域内和跨域结果。
    })  # 完成指标文件写入。


if __name__ == "__main__":  # 只有直接执行脚本时才启动训练。
    main()  # 调用训练和评估主流程。
