"""Load labelled pairs, remove overlapping unordered pairs and make fixed samples."""  # 本模块负责配对数据读取、去重和固定抽样。

import json  # 用于把 JSONL 的每一行解析成 Python 字典。
from collections import defaultdict  # 让没有出现过的句对键自动得到一个空列表。
from pathlib import Path  # 用 Path 拼接文件路径并读取数据。

from sklearn.model_selection import train_test_split  # 使用 sklearn 的分层抽样保留类别比例。


DATA = Path(__file__).resolve().parent / "data"  # 用源码位置定位数据目录，避免依赖启动命令所在目录。
FILES = {  # 定义 split 名称与数据文件的对应关系，遍历顺序决定重复句对优先保留在哪个 split。
    "test": "lcqmc/test.jsonl",  # 优先保留独立的 LCQMC 域内测试集。
    "afqmc": "afqmc/validation.jsonl",  # AFQMC 使用有标签的 validation 做跨域测试。
    "validation": "lcqmc/validation.jsonl",  # LCQMC 验证集用于选权重和标定阈值。
    "train": "lcqmc/train_sample_30k.jsonl",  # 最后处理 LCQMC 训练池，排除与前面各集重合的句对。
}  # 结束文件映射。


def pair_key(a, b):  # 把一对句子转成与句子顺序无关的判重键。
    return tuple(sorted((" ".join(a.split()), " ".join(b.split()))))  # 先合并连续空白，再排序，所以 A/B 与 B/A 得到相同的键。


def load_split(path):  # 从一个 JSONL 文件读取样本，并按判重键分组。
    groups = defaultdict(list)  # 每个键对应文件中出现的全部原始样本。
    with path.open(encoding="utf-8-sig") as source:  # 以 UTF-8 读取，同时允许文件头带 BOM。
        for number, line in enumerate(source, 1):  # 从 1 开始记录行号，便于定位坏数据。
            row = json.loads(line)  # 把当前这一行转换成字典。
            a, b, label = row["sentence1"], row["sentence2"], row["label"]  # 提取原始文本和二分类标签，原始句序仍然保留。
            if not all(isinstance(text, str) and text.strip() for text in (a, b)) or label not in (0, 1):  # 检查两句都是非空字符串，且标签属于 0、1。
                raise ValueError(f"{path.name}:{number}: expected two texts and a binary label")  # 用文件名和行号指出哪条样本违反数据约定。
            groups[pair_key(a, b)].append((a, b, int(label)))  # 两句互换的样本也归到同一组，保留文本和整数标签。
    return groups  # 返回该文件的句对分组。


def stratified(rows, limit, seed):  # 从清洗后的样本中按原标签比例取固定大小的子集。
    if limit == 0 or limit >= len(rows):  # 上限为 0 或已覆盖全部样本时，直接保留完整数据。
        return rows  # 完整保留时沿用当前样本顺序。
    subset, _ = train_test_split(rows, train_size=limit, random_state=seed, stratify=[row[2] for row in rows])  # 用标签分层并固定随机种子，取前一份子集，忽略其余样本。
    return subset  # 返回最终参与本次实验的样本。


def prepare_splits(limits, seed):  # 为每个 split 准备清洗数据和审核统计。
    used = set()  # 记录此前 split 出现过的句对键，防止跨集重合。
    splits, audit = {}, {}  # 分别保存实际样本和清洗统计。
    for name, filename in FILES.items():  # 按 FILES 中的顺序处理各个 split。
        groups = load_split(DATA / filename)  # 加载该 split 的原始数据，并按无序句对分组。
        clean = []  # 收集这个 split 可以实际使用的样本。
        stats = {"raw": sum(map(len, groups.values())), "conflict_rows": 0, "overlap_rows": 0, "duplicate_rows": 0}  # 统计原始行数，以及冲突、跨集重合、同标签重复的行数。
        for key, rows in groups.items():  # 逐个检查句对子组。
            if key in used:  # 如果这个键已经出现在优先级更高的 split，就排除当前组。
                stats["overlap_rows"] += len(rows)  # 跨集重合的组内所有行都计入排除数。
            elif len({row[2] for row in rows}) > 1:  # 同一键出现不同标签时，无法确定该保留哪个标签。
                stats["conflict_rows"] += len(rows)  # 将冲突组所有行计入排除数。
            else:  # 其余组只含一个标签，可以保留一条原始记录。
                clean.append(rows[0])  # 保留第一条，原始文本与句序供模型编码使用。
                stats["duplicate_rows"] += len(rows) - 1  # 只把多余的行计为重复。
        used.update(groups)  # 记录所有已见键，包括冲突组，防止它们从低优先级 split 重新进入实验。
        selected = stratified(clean, limits[name], seed)  # 先完成清洗，再按标签比例抽样。
        if {row[2] for row in selected} != {0, 1}:  # 检查抽样结果同时包含正例和负例。
            raise ValueError(f"{name}: expected both labels after cleaning and sampling")  # 只有单类时停止，以免训练或指标失去意义。
        stats.update(clean=len(clean), used=len(selected), positive=sum(row[2] for row in selected))  # 记录清洗后大小、抽样大小和正例数。
        splits[name], audit[name] = selected, stats  # 把样本和统计写入对应的 split。
    return splits, audit  # 返回可供训练使用的数据，以及可保存的审核记录。
