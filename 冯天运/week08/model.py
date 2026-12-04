"""BiEncoder and CrossEncoder following the Week08 BERT model definitions."""  # 定义 Week08 作业里的双塔模型、交互模型和批量编码。

from pathlib import Path  # 用 Path 查找本地基模目录。

import torch  # 构造批量标签张量并指定整数数据类型。
from torch import nn  # 提供模型基类、Dropout 和线性分类层。
from torch.nn import functional as F  # 提供向量归一化等无状态张量操作。
from transformers import AutoConfig, AutoTokenizer, BertConfig, BertModel  # 从本地读取配置和分词器，并构建 BERT 编码器。


DEFAULT_BASE = "chinese-roberta-wwm-ext"  # 设置作业默认使用的中文 RoBERTa 基模。
HERE = Path(__file__).resolve().parent  # 取得作业源码所在目录。
BASES = HERE.parents[1] / "pretrain_models"  # 定位主课程目录中供各周复用的基模目录。


def resolve_base(name):  # 把用户输入的基模名字或路径解析成本地目录。
    candidate = Path(name).expanduser()  # 将输入转成路径，并展开用户主目录符号。
    for path in (candidate, HERE / "models" / candidate, BASES / candidate):  # 依次检查直接路径、作业随附模型和课程共享模型。
        if (path / "config.json").is_file():  # 检查是否含有 Hugging Face 配置文件。
            return path.resolve()  # 返回规范化的绝对路径。
    raise FileNotFoundError(f"Local BERT model not found: {name}")  # 所有候选都找不到时，提示原始输入以便排查。


def build_backbone(path, layers, pretrained):  # 按预设层数构建两个架构共用的 BERT 骨干。
    config = AutoConfig.from_pretrained(path, local_files_only=True)  # 只读取磁盘上的配置，不发起模型下载。
    if not isinstance(config, BertConfig) or not 1 <= layers <= config.num_hidden_layers:  # 检查基模是 BERT 兼容架构，且需要的层数不超过原有层数。
        raise ValueError("Expected a BERT-compatible encoder and a valid number of layers")  # 对错误架构或层数立即报错。
    config.num_hidden_layers = layers  # 只实例化前 layers 个 Transformer 层。
    if pretrained:  # 训练时需要使用已有的预训练参数。
        return BertModel.from_pretrained(path, config=config, add_pooling_layer=False, local_files_only=True)  # 加载本地预训练权重，跳过本项目用不到的 BERT pooler。
    return BertModel(config, add_pooling_layer=False)  # 推理时先建结构，之后由作业 checkpoint 填入参数。


def mean_pool(hidden, mask):  # 对每条文本里被 attention_mask 标记为有效的位置求均值。
    weights = mask.unsqueeze(-1).to(hidden.dtype)  # 将 [B, L] 掩码扩成 [B, L, 1]，用于逐 token 广播。
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)  # 只累加有效 token；分母至少为 1，避免除零，输出形状为 [B, H]。


class BiEncoder(nn.Module):  # 双塔模型使用共享权重分别编码两段文本。
    def __init__(self, backbone):  # 接收已构建好的 BERT 骨干。
        super().__init__()  # 初始化 PyTorch 模块内部的状态。
        self.bert = backbone  # 把骨干注册为模型子模块，两边输入复用这一份权重。
        self.dropout = nn.Dropout(0.1)  # 训练时随机丢弃部分特征，评估时自动停用。

    def encode(self, batch):  # 把一个批次的单句编码成单位句向量。
        hidden = self.bert(**batch, return_dict=True).last_hidden_state  # 读取最后一层的 token 向量，形状为 [B, L, H]。
        return F.normalize(self.dropout(mean_pool(hidden, batch["attention_mask"])), dim=-1)  # 做带掩码的均值池化和 Dropout，再沿特征维归一化。

    def forward(self, first, second):  # 分别接收两句各自的 token 批次。
        return (self.encode(first) * self.encode(second)).sum(dim=-1)  # 两个单位向量逐元素相乘后求和，得到每个句对的余弦分数 [B]。


class CrossEncoder(nn.Module):  # 交互模型把句对一起送入注意力编码器。
    def __init__(self, backbone):  # 接收同规格的 BERT 骨干。
        super().__init__()  # 初始化 PyTorch 模块内部的状态。
        self.bert = backbone  # 保存用来联合编码两句话的 BERT。
        self.dropout = nn.Dropout(0.1)  # 训练时对池化特征使用 Dropout。
        self.classifier = nn.Linear(backbone.config.hidden_size, 2)  # 把隐藏向量映射进两个类别的 logits。

    def forward(self, batch):  # 接收已经联合分词的句对批次。
        hidden = self.bert(**batch, return_dict=True).last_hidden_state  # 获取两段文本相互注意后的 token 向量，输出形状为 [B, L, H]。
        # 用均值池化直接聚合两句的有效 token 表示。
        return self.classifier(self.dropout(mean_pool(hidden, batch["attention_mask"])))  # 池化并经过分类头，返回形状 [B, 2] 的未归一化 logits。


def build_model(kind, path, layers, pretrained=True):  # 根据 kind 创建指定架构，训练和推理共用同一构建入口。
    backbone = build_backbone(path, layers, pretrained)  # 先加载权重或构建空骨干，取决于调用场景。
    return BiEncoder(backbone) if kind == "bi" else CrossEncoder(backbone)  # 双塔接收两组 token，交互模型接收一组拼接输入。


class PairCollator:  # 将 DataLoader 取出的原始句对转换成模型可用的张量。
    def __init__(self, kind, path, max_length):  # 记录分词时要用的模型类型和长度限制。
        self.kind = kind  # 保存架构类型，决定独立还是联合分词。
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)  # 使用与本地基模对应的词表和分词配置。
        self.max_length = max_length  # 保存 tokenizer 的 token 数量上限。

    def __call__(self, rows):  # DataLoader 在每次组合批次时调用此方法。
        first, second, labels = zip(*rows)  # 把一批三元组拆为第一句、第二句和标签三个序列。
        options = {"padding": True, "truncation": True, "max_length": self.max_length, "return_tensors": "pt"}  # 截断超长输入并按当前批次补齐，输出 PyTorch 张量。
        if self.kind == "bi":  # BiEncoder 要求两句独立分词。
            batches = (self.tokenizer(list(first), **options), self.tokenizer(list(second), **options))  # 对整批第一句和整批第二句分别调用 tokenizer。
        else:  # CrossEncoder 需要把同一对的两句拼接。
            batches = (self.tokenizer(list(first), list(second), **options),)  # 让 tokenizer 插入句对分隔标记，并用单元素元组统一调用方式。
        return batches, torch.tensor(labels, dtype=torch.long)  # 返回模型输入和形状为 [B] 的整数标签。


def model_scores(kind, output):  # 把两种模型的原始输出转换为可比较同类样本的标量分数。
    return output if kind == "bi" else output.softmax(dim=-1)[:, 1]  # 双塔直接返回余弦；交互模型取 softmax 后下标为 1 的正类分数。
