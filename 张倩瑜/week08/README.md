# Week08 · Credit Risk Data Lineage 去重与依赖匹配

对照课件 `week8_去重与相似` 的方法阶梯，做 **credit / market risk data lineage** 场景下的：

1. **去重（Semantic Matching）**：跨系统字段 / Method 是否业务等价  
2. **依赖（Dependency Discovery）**：上下游是否存在真实业务 / 代码依赖  

统一二分类句对格式，主指标 **F1(正例)**（正例仅约 30%，Acc 会被多数类托高）。

## 数据从哪来

GPT 分享结论：公开 Credit Risk 表本身不够；需要的是 **代码库 + FIBO 语义 + OpenLineage 血缘模型** 上的匹配 / 依赖语料。

| 资源 | 在本作业中的用法 |
|---|---|
| LendingClub / IFRS9 / RiskEngine 等公开风控代码概念 | 字段别名、Method、公式模板 |
| **FIBO** | 业务概念 Ground Truth（`LoanOrCredit.ExposureAtDefault` 等） |
| **OpenLineage** Job / Dataset / DERIVED_FROM 话术 | 依赖边的表面表述 |
| week07 lineage schema（EAD/LGD/PD/FRTB…） | 实体池与真依赖图 |

网上没有现成「风控 lineage 去重+依赖」标注集，因此用 `data/build_pairs.py` 合成：

| split | n | 正例率 | 任务配比（约） |
|---|---:|---:|---|
| train | **10,000** | 30% | dedup ~55% / dependency ~45% |
| validation | 1,000 | 30% | 同上 |
| test | **1,000** | 30% | 同上 |

难负例刻意包含 GPT 强调的 case：贷款 **EAD ≠ OTC SA-CCR exposure**（同叫 exposure、公式形似、业务不等价）。

```bash
python data/build_pairs.py --train_n 10000 --val_n 1000 --test_n 1000 --pos_rate 0.30 --seed 42
```

## 方法（对照 PPT）

| 类型 | 方法 | 脚本 |
|---|---|---|
| 词面基线 | 编辑距离 / 字符 Jaccard | `baseline/edit_distance.py` |
| 词面基线 | BM25 | `baseline/bm25.py` |
| 弱监督基线 | TF-IDF + LinearSVC | `baseline/tfidf_svm.py` |
| 表示型 | BiEncoder + Cosine / Triplet | `biencoder/train.py` |
| 交互型 | CrossEncoder + CE | `crossencoder/train.py` |
| 对比 | val 定阈值 → test 报告 + 分任务 F1 | `eval/compare_lineage.py` |

模型：`bert-base-uncased`（英文 lineage 语料；复用 week07 `pretrain_models` junction）。

## 一键复现

```bash
# 环境：已装 torch / transformers / scikit-learn / matplotlib 的 conda
python data/build_pairs.py
python baseline/edit_distance.py
python baseline/bm25.py
python baseline/tfidf_svm.py
python biencoder/train.py --loss cosine  --epochs 3 --num_hidden_layers 4 --batch_size 32 --max_length 128 --seed 42
python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --max_length 128 --seed 42
python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 16 --max_length 256 --seed 42 --select_metric pos_f1
python eval/compare_lineage.py
```

## 本机实测（test n=1000，正例 30%）

阈值在 **validation** 上搜索（或取 checkpoint 阈值），在 **test** 上报告。

| 方法 | Acc | F1(w) | **F1(正例)** | dedup F1p | dep F1p |
|---|---:|---:|---:|---:|---:|
| 编辑距离 | 0.697 | 0.575 | **0.000** | 0.000 | 0.000 |
| 字符 Jaccard | 0.687 | 0.652 | **0.312** | 0.127 | 0.514 |
| BM25 | 0.648 | 0.641 | **0.376** | 0.228 | 0.589 |
| TF-IDF + LinearSVC | 0.957 | 0.957 | **0.930** | 1.000 | 0.857 |
| BiEncoder Cosine | 0.951 | 0.950 | **0.914** | 0.965 | 0.850 |
| BiEncoder Triplet | 0.870 | 0.869 | **0.780** | 0.853 | 0.675 |
| **CrossEncoder** | 0.983 | 0.983 | **0.972** | 1.000 | **0.942** |

图：`outputs/figures/lineage_method_comparison_bar.png`  
明细：`outputs/logs/lineage_method_comparison.json`

## 结论（对齐课件四条）

1. **不均衡必须看 F1(正例)**：全判负例 Acc≈0.70，但 F1(正例)=0；编辑距离正好踩中这个坑。  
2. **词面召回不够**：BM25 / Jaccard 在「code 视角 vs business 视角」正例上崩得很厉害。  
3. **TF-IDF 在封闭本体上很强**：实体共现可记；但 **dependency** 上已被 CrossEncoder 拉开（0.857 → 0.942）。  
4. **生产形态仍是 Bi 召回 + Cross 精排**：Cosine BiEncoder 可预计算向量做全库去重；CrossEncoder 对依赖边精排最准。Triplet 样本更少（仅正例构三元组），本设定下弱于 Cosine。

## 目录

```
week08/
├── data/build_pairs.py          # 10k/1k 生成器
├── data/lineage_match/          # train/validation/test.jsonl + stats.json
├── baseline/ biencoder/ crossencoder/
├── common/                      # 课件公共底座（已切到 lineage_match + uncased）
├── eval/compare_lineage.py
├── outputs/{logs,figures,checkpoints}/
└── pretrain_models/bert-base-uncased -> week07
```
