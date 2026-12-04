# 概述

本项目在同一份中文问句对上，横向对比了词面基线（编辑距离 / TF-IDF / BM25）、BiEncoder（cosine 与 triplet 两种训练目标）、CrossEncoder 以及 DeepSeek LLM zero-shot，所有方法使用同一训练/验证/测试划分与同一套指标。

## 1. 任务与数据

- 任务：判断两句话是否表达同一诉求（相关 label=1，不相关 label=0）。
- 数据：`train_sample_10k.jsonl`（10,000 对）+ `validation.jsonl`（8,620 对）用于训练/校准；`test.jsonl`（8,620 对，正例 50.84%）只做最终评测。
- 训练口径：训练池按标签分层留出 10%（1,862 对）作校准集，用于选最优 epoch 和判别阈值；测试集不参与任何拟合或调参。

## 2. 方法

| 方法 | 类型 | 关键设置 |
|---|---|---|
| 编辑距离 / TF-IDF / BM25 | 词面基线 | 字符级归一化编辑距离、字符 1~3 gram TF-IDF、单字+双字 BM25 |
| BiEncoder（cosine） | 表示型双塔 | bert-base-chinese 12 层（102.3M），mean pooling + L2，CosineEmbeddingLoss |
| BiEncoder（triplet） | 表示型双塔 | 从 cosine checkpoint 继续训练；BM25 挖 hard negative，并用初始模型过滤假负例（余弦 ≥0.85 跳过） |
| CrossEncoder | 交互型 | `[CLS] s1 [SEP] s2 [SEP]` 输入，CrossEntropy 二分类 |
| LLM zero-shot | 零样本 | DeepSeek `deepseek-flash`，逐条判断，temperature=0，关闭 thinking |

## 3. 测试集结果

| 方法 | Acc | F1（相关类） | AUC | 备注 |
|---|---:|---:|---:|---|
| 编辑距离 | 0.6379 | 0.7062 | — | 阈值 0.0698 |
| TF-IDF（char 1-3） | 0.6559 | 0.7234 | — | 阈值 0.0280 |
| BM25（k1=1.5, b=0.75） | 0.6709 | 0.7232 | — | 阈值 0.1054 |
| LLM zero-shot（DeepSeek）* | 0.7600 | 0.8006 | — | 600 条子集；P=0.7136，R=0.9117 |
| BiEncoder（cosine） | 0.8238 | 0.8321 | 0.8967 | 阈值 0.6885 |
| BiEncoder（triplet） | 0.8242 | 0.8390 | 0.8950 | 阈值 0.4947，从 cosine 继续训练 |
| CrossEncoder | 0.8469 | 0.8488 | 0.9251 | 阈值 0.5（argmax） |

\* LLM 章节评测的是测试集索引 400 起的 600 条（正例 52.83%），与全量 8,620 条口径略有差异，故仅供横向参考。

## 4. 主要结论

1. **微调 BERT 显著优于词面方法**：BM25 / TF-IDF 的 F1 约 0.72，BiEncoder 提升到 0.832，CrossEncoder 达到 0.849（约 +12.6 个百分点），说明该任务的核心是同义/意图匹配，字面重合远远不够。
2. **CrossEncoder 精度最高，但推理形态不同**：F1 0.8488、AUC 0.9251，比最佳 BiEncoder 高约 0.010；代价是每对句子都要完整过一次 BERT，无法预计算向量，只适合精排 Top-K，不适合百万级召回。
3. **三元组 + 难负例能小幅提升 BiEncoder**：cosine 模型继续用 triplet 训练后，测试 F1 0.8321 → 0.8390，提升主要来自召回（0.859 → 0.901），精确率从 0.807 降到 0.785，阈值从 0.6885 降到 0.4947。注意 BM25 top-1「最难负例」中抽样约 82% 其实是未标注的重复/同义句，直接用会把正例推开（F1 掉到约 0.80）；加模型余弦过滤后才转为正收益。
4. **LLM zero-shot 是「高召回、低精确」的可用基线**：F1 0.8006，高于词面方法但低于微调 BERT；召回 0.912、精确率 0.714，且对提示词敏感（验证集 100 条上，严格版 F1 0.688、意图版 0.831）。优点是零训练、可解释、适合冷启动与弱标注；缺点是约 0.68s/条、有 API 成本，不适合高 QPS 线上。
5. **工程选型**：生产形态仍是「BiEncoder 召回（可预计算 + ANN）+ CrossEncoder 精排 + 验证集标定阈值」；LLM 更适合离线弱标注、难例挖掘或兜底，而不是直接承担全量流量。

## 5. 口径说明

- F1 一律为相关类（label=1）的 F1；Acc 为整体准确率；测试集全判「相关」的参考线为 Acc=0.5084 / F1=0.6741。
- 所有可训练方法只用测试集做最终评测一次；阈值来自验证集/校准集，不按测试集调参。
- 数据本身存在标注噪声（部分语义相近的句子被标为 0），这是各方法 F1 的共同上限来源；CrossEncoder 与 LLM 的误判也多集中在这类「近义但标注为负」的样本上。




# 训练过程
## base
(base) PS D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\base> python base.py --data-dir ../data --save-json base_eval.json
==============================================================================
文本匹配 · 词面基线（编辑距离 / TF-IDF / BM25）
==============================================================================
数据目录：D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data
训练集 10,000 条 | 验证集 8,620 条 | 测试集 8,620 条

==============================================================================
最终结果（阈值在验证集上选定，测试集只做最终评测）
==============================================================================
训练语料：训练集 + 验证集，去重后 16,931 句
验证集：8,620 条   |   测试集：8,620 条
参考线：测试集全判「相关」 Acc=0.5084  F1=0.6741（测试集正例占比 50.84%）

方法                  阈值    验证Acc  验证F1  测试Acc  测试F1
--------------------------------------------------------------
编辑距离              0.0698   0.6350  0.7008   0.6379  0.7062
TF-IDF(char 1-3)      0.0280   0.6610  0.7233   0.6559  0.7234
BM25(k1=1.5, b=0.75)  0.1054   0.6720  0.7211   0.6709  0.7232

注：F1 为相关类（label=1）的 F1；Acc=准确率，F1w=加权 F1（仅参考）。
    阈值搜索目标是验证集正例 F1；验证集同时参与了 TF-IDF/BM25 的统计量拟合，
    因此验证分数偏乐观，**测试集一行才是最终结果**。

[1/3] 编辑距离   (耗时 1.1s)
   相似度       : 1 - 编辑距离 / max(句长)
   分数区间  : 0.0000 ~ 0.8750（验证集）
   选定阈值  : 0.0698（按验证集正例 F1 精确搜索）
   验证集    : Acc=0.6350  P=0.5956  R=0.8512  F1=0.7008  F1w=0.6169
   混淆矩阵  : TP=3685  FP=2502  FN=644  TN=1789
   测试集    : Acc=0.6379  P=0.6010  R=0.8560  F1=0.7062  F1w=0.6188
   混淆矩阵  : TP=3751  FP=2490  FN=631  TN=1748

[2/3] TF-IDF(char 1-3)   (耗时 1.1s)
   特征数       : 85753
   分数区间  : 0.0000 ~ 0.9334（验证集）
   选定阈值  : 0.0280（按验证集正例 F1 精确搜索）
   验证集    : Acc=0.6610  P=0.6129  R=0.8822  F1=0.7233  F1w=0.6433
   混淆矩阵  : TP=3819  FP=2412  FN=510  TN=1879
   测试集    : Acc=0.6559  P=0.6116  R=0.8852  F1=0.7234  F1w=0.6356
   混淆矩阵  : TP=3879  FP=2463  FN=503  TN=1775

[3/3] BM25(k1=1.5, b=0.75)   (耗时 1.0s)
   语料句数      : 16931
   平均token数  : 25.91
   分数区间  : 0.0000 ~ 0.9313（验证集）
   选定阈值  : 0.1054（按验证集正例 F1 精确搜索）
   验证集    : Acc=0.6720  P=0.6293  R=0.8441  F1=0.7211  F1w=0.6619
   混淆矩阵  : TP=3654  FP=2152  FN=675  TN=2139
   测试集    : Acc=0.6709  P=0.6317  R=0.8457  F1=0.7232  F1w=0.6598
   混淆矩阵  : TP=3706  FP=2161  FN=676  TN=2077

结果已保存：D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\base\base_eval.json

## biencoder
(base) PS D:\deeplearning> & D:/Users/52963/anaconda3/python.exe d:/deeplearning/week8/week8-文本匹配/week8-文本匹配/homework/biencoder/biencoder_valid.py
==============================================================================
BiEncoder 验证（不训练，阈值来自 checkpoint）
==============================================================================
checkpoint : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\biencoder\biencoder_best.pt
BERT 路径  : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\bert-base-chinese
设备       : cuda  (NVIDIA GeForce RTX 3080 Laptop GPU)
模型配置   : pool=mean, layers=12, max_length=64
判别阈值   : 0.6885（来自 checkpoint）
最佳 epoch : 3
数据       : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\test.jsonl  (8,620 对)
模型参数量 : 102.3M

开始评测...

==============================================================================
test 集结果（8,620 条，阈值 0.6885）
==============================================================================
  Accuracy    : 0.8238
  Precision   : 0.8070   (相关类 label=1)
  Recall      : 0.8587   (相关类 label=1)
  F1          : 0.8321   (相关类 label=1)
  F1 weighted : 0.8235   (仅参考)
  AUC         : 0.8967
  混淆矩阵    : TP=3763  FP=900  FN=619  TN=3338
  相似度区间  : -0.3495 ~ 0.9997
  判正例比例  : 0.5410
  耗时        : 19.8s (2.29 ms/对)

  对照：checkpoint 记录的训练结束时测试集 Acc=0.8238  F1=0.8321

  参考线：全判相关 Acc=0.5084  F1=0.6741（正例占比 50.84%）

结果已保存 : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\biencoder\biencoder_test_eval.json



## crossencoder
(base) PS D:\deeplearning> & D:/Users/52963/anaconda3/python.exe d:/deeplearning/week8/week8-文本匹配/week8-文本匹配/homework/crossencoder/crossencoder_train.py
================================================================================
CrossEncoder（交互型）文本匹配 · 训练与评测
================================================================================
设备        : cuda  (NVIDIA GeForce RTX 3080 Laptop GPU)
BERT 路径   : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\bert-base-chinese
输出目录    : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder
  载入 train     : 10,000 对  (D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\train_sample_10k.jsonl)
  载入 validation: 8,620 对  (D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\validation.jsonl)
  载入 test      : 8,620 对

训练对 16,758 | 校准对（未参与训练）1,862 | 测试对 8,620

Tokenize 中...
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
  Tokenize 完成，耗时 5.8s

模型参数量：102.3M  (层数=12, max_length=128)
总训练步数 1572 | warmup 157 | batch 32 | lr 2e-05 | epochs 3 | 判定阈值 0.5
  epoch 1/3  step 50/524  loss=0.7278  acc=0.4813  lr=6.37e-06  8s
  epoch 1/3  step 100/524  loss=0.6764  acc=0.5600  lr=1.27e-05  16s
  epoch 1/3  step 150/524  loss=0.6369  acc=0.6148  lr=1.91e-05  23s
  epoch 1/3  step 200/524  loss=0.6111  acc=0.6441  lr=1.94e-05  31s
  epoch 1/3  step 250/524  loss=0.5938  acc=0.6633  lr=1.87e-05  38s
  epoch 1/3  step 300/524  loss=0.5758  acc=0.6817  lr=1.80e-05  46s
  epoch 1/3  step 350/524  loss=0.5606  acc=0.6964  lr=1.73e-05  53s
  epoch 1/3  step 400/524  loss=0.5480  acc=0.7084  lr=1.66e-05  61s
  epoch 1/3  step 450/524  loss=0.5368  acc=0.7172  lr=1.59e-05  69s
  epoch 1/3  step 500/524  loss=0.5269  acc=0.7252  lr=1.52e-05  77s
  epoch 1/3  step 524/524  loss=0.5238  acc=0.7285  lr=1.48e-05  81s

[epoch 1/3] train_loss=0.5238  train_acc=0.7285  耗时 84s
  校准集     : Acc=0.8067  P=0.7693  R=0.8766  F1=0.8195  F1w=0.8057  AUC=0.8795
            混淆矩阵: TP=817  FP=245  FN=115  TN=685
  ★ 刷新最优，保存 checkpoint
  epoch 2/3  step 50/524  loss=0.3510  acc=0.8462  lr=1.41e-05  7s
  epoch 2/3  step 100/524  loss=0.3629  acc=0.8403  lr=1.34e-05  15s
  epoch 2/3  step 150/524  loss=0.3549  acc=0.8450  lr=1.27e-05  23s
  epoch 2/3  step 200/524  loss=0.3520  acc=0.8477  lr=1.20e-05  31s
  epoch 2/3  step 250/524  loss=0.3532  acc=0.8468  lr=1.13e-05  38s
  epoch 2/3  step 300/524  loss=0.3507  acc=0.8486  lr=1.06e-05  46s
  epoch 2/3  step 350/524  loss=0.3430  acc=0.8513  lr=9.87e-06  54s
  epoch 2/3  step 400/524  loss=0.3392  acc=0.8532  lr=9.16e-06  62s
  epoch 2/3  step 450/524  loss=0.3401  acc=0.8522  lr=8.45e-06  70s
  epoch 2/3  step 500/524  loss=0.3394  acc=0.8529  lr=7.75e-06  78s
  epoch 2/3  step 524/524  loss=0.3393  acc=0.8531  lr=7.41e-06  82s

[epoch 2/3] train_loss=0.3393  train_acc=0.8531  耗时 85s
  校准集     : Acc=0.8383  P=0.8631  R=0.8047  F1=0.8329  F1w=0.8382  AUC=0.9111
            混淆矩阵: TP=750  FP=119  FN=182  TN=811
  ★ 刷新最优，保存 checkpoint
  epoch 3/3  step 50/524  loss=0.2210  acc=0.9100  lr=6.70e-06  8s
  epoch 3/3  step 100/524  loss=0.2209  acc=0.9106  lr=5.99e-06  16s
  epoch 3/3  step 150/524  loss=0.2180  acc=0.9110  lr=5.29e-06  23s
  epoch 3/3  step 200/524  loss=0.2154  acc=0.9141  lr=4.58e-06  31s
  epoch 3/3  step 250/524  loss=0.2103  acc=0.9156  lr=3.87e-06  39s
  epoch 3/3  step 300/524  loss=0.2073  acc=0.9176  lr=3.17e-06  47s
  epoch 3/3  step 350/524  loss=0.2074  acc=0.9178  lr=2.46e-06  55s
  epoch 3/3  step 400/524  loss=0.2090  acc=0.9166  lr=1.75e-06  63s
  epoch 3/3  step 450/524  loss=0.2097  acc=0.9167  lr=1.05e-06  71s
  epoch 3/3  step 500/524  loss=0.2105  acc=0.9164  lr=3.39e-07  79s
  epoch 3/3  step 524/524  loss=0.2098  acc=0.9163  lr=0.00e+00  82s

[epoch 3/3] train_loss=0.2098  train_acc=0.9163  耗时 86s
  校准集     : Acc=0.8480  P=0.8523  R=0.8423  F1=0.8473  F1w=0.8480  AUC=0.9158
            混淆矩阵: TP=785  FP=136  FN=147  TN=794
  ★ 刷新最优，保存 checkpoint

================================================================================
训练完成 · 最终结果
================================================================================
最佳 epoch : 3/3（校准集 F1=0.8473）
判定规则   : softmax(相关类概率) >= 0.5
  校准集     : Acc=0.8480  P=0.8523  R=0.8423  F1=0.8473  F1w=0.8480  AUC=0.9158
            混淆矩阵: TP=785  FP=136  FN=147  TN=794
  测试集     : Acc=0.8469  P=0.8520  R=0.8457  F1=0.8488  F1w=0.8469  AUC=0.9251
            混淆矩阵: TP=3706  FP=644  FN=676  TN=3594

训练总耗时 : 273.4s
参考线     : 测试集全判相关 Acc=0.5084  F1=0.6741（正例占比 50.84%）

权重   → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_best.pt
结果   → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_results.json
预测   → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_test_predictions.jsonl
日志   → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_console.log

(base) PS D:\deeplearning> & D:/Users/52963/anaconda3/python.exe d:/deeplearning/week8/week8-文本匹配/week8-文本匹配/homework/crossencoder/crossencoder_valid.py
==============================================================================
CrossEncoder 验证（不训练，阈值来自 checkpoint）
==============================================================================
checkpoint : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_best.pt
BERT 路径  : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\bert-base-chinese
设备       : cuda  (NVIDIA GeForce RTX 3080 Laptop GPU)
模型配置   : layers=12, max_length=128, dropout=0.1
判定阈值   : 0.5000（来自 checkpoint，0.5 即 argmax）
最佳 epoch : 3
数据       : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\test.jsonl  (8,620 对)
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
Be aware, overflowing tokens are not returned for the setting you have chosen, i.e. sequence pairs with the 'longest_first' truncation strategy. So the returned list will always be empty even if some tokens have been removed.
模型参数量 : 102.3M

开始评测...

==============================================================================
test 集结果（8,620 条，阈值 0.5000）
==============================================================================
  Accuracy    : 0.8469
  Precision   : 0.8520   (相关类 label=1)
  Recall      : 0.8457   (相关类 label=1)
  F1          : 0.8488   (相关类 label=1)
  F1 weighted : 0.8469   (仅参考)
  AUC         : 0.9251
  混淆矩阵    : TP=3706  FP=644  FN=676  TN=3594
  概率区间    : 0.0002 ~ 0.9997
  判正例比例  : 0.5046
  耗时        : 14.8s (1.72 ms/对)

  对照：checkpoint 记录的训练结束时测试集 Acc=0.8469  F1=0.8488

  参考线：全判相关 Acc=0.5084  F1=0.6741（正例占比 50.84%）

结果已保存 : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\crossencoder\crossencoder_test_eval.json

## biencoder + bm25 找真难负例 - 三元组训练
(base) PS D:\deeplearning> & "D:\Users\52963\anaconda3\python.exe" "D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\biencoder\biencoder_valid.py" --checkpoint "D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\biencoder\biencoder_triplet_best.pt"
==============================================================================
BiEncoder 验证（不训练，阈值来自 checkpoint）
==============================================================================
checkpoint : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\biencoder\biencoder_triplet_best.pt
BERT 路径  : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\bert-base-chinese
设备       : cuda  (NVIDIA GeForce RTX 3080 Laptop GPU)
模型配置   : pool=mean, layers=12, max_length=64
判别阈值   : 0.4947（来自 checkpoint）
最佳 epoch : 1
数据       : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\test.jsonl  (8,620 对)
模型参数量 : 102.3M

开始评测...

==============================================================================
test 集结果（8,620 条，阈值 0.4947）
==============================================================================
  Accuracy    : 0.8242
  Precision   : 0.7850   (相关类 label=1)
  Recall      : 0.9010   (相关类 label=1)
  F1          : 0.8390   (相关类 label=1)
  F1 weighted : 0.8230   (仅参考)
  AUC         : 0.8950
  混淆矩阵    : TP=3948  FP=1081  FN=434  TN=3157
  相似度区间  : -0.4507 ~ 0.9997
  判正例比例  : 0.5834
  耗时        : 19.9s (2.31 ms/对)

  对照：checkpoint 记录的训练结束时测试集 Acc=0.8242  F1=0.8390

  参考线：全判相关 Acc=0.5084  F1=0.6741（正例占比 50.84%）

结果已保存 : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\outputs\biencoder\biencoder_test_eval.json

# LLM zero shot
(base) PS D:\deeplearning> & "D:\Users\52963\anaconda3\python.exe" "D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\llm_zero_shot\llm_zero_shot.py" --start 400 --n 600 --data_dir "D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data"
==============================================================================
DeepSeek Zero-Shot 语义匹配
==============================================================================
数据文件   : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\data\test.jsonl
模型       : deepseek-flash  (temperature=0, thinking=disabled)
样本       : 第 400 条起的前 600 条
输出目录   : D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\llm_zero_shot
实际读入   : 600 条（正例 317，负例 283）
LLM 预测: 100%|##########| 600/600 [06:50<00:00,  1.46it/s]

==============================================================================
Zero-Shot 测试结果
==============================================================================
请求条数   : 600
有效响应   : 600（解析成功 100.0%）
失败/解析失败: 0
Accuracy   : 0.7600
Precision  : 0.7136   (相关类 label=1)
Recall     : 0.9117   (相关类 label=1)
F1         : 0.8006   (相关类 label=1)
F1 weighted: 0.7525   (仅参考)
混淆矩阵   : TP=289  FP=116  FN=28  TN=167
耗时       : 410.4s（684 ms/条）
参考线     : 全判相关 Acc=0.5283  F1=0.6914（正例占比 52.83%）

逐条预测   → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\llm_zero_shot\llm_zero_shot_predictions.jsonl
指标       → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\llm_zero_shot\llm_zero_shot_metrics.json
日志       → D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework\llm_zero_shot\llm_zero_shot_console.log

# 简历描述（航空工单 FAQ 场景）

> 说明：以下为简历版表述，按「航空工单运维系统 / FAQ 相似问题匹配」场景改写。业务指标为不均衡数据口径（F1(w) / Acc / 检索指标）；本仓库公开测试集是平衡数据、按 F1(正例) 统计（BiEncoder 0.832 / Triplet 0.839 / CrossEncoder 0.849，见概述表），两套口径不可直接横比。

**航空工单智能运维：FAQ 相似问题召回与去重**

- 背景：工单/公告事件表存在同一事件多条重复记录，FAQ 知识库依赖字面检索；目标是以工单标题为 query 召回相似问题，支撑自动去重、相似问题推荐与知识库语义检索。
- 对比 BiEncoder（Cosine / Triplet）与 CrossEncoder 两条技术路线，统一 Acc / F1(weighted) / F1(正例) 评估口径，明确「双塔召回 vs 交互精排」的精度-时延取舍。
- 在验证集上做 101 点阈值搜索并写入 checkpoint；设计双阈值策略（0.85 自动合并 / 0.60 灰区人工复核），兼顾去重准确率与人工成本。
- 基于 10,353 条历史工单/FAQ 标题构建 FAISS 向量索引，横向评测 bge、Qwen3 与自训 BiEncoder 三种 embedding；线上采用 BM25（专名/数字）+ BiEncoder 召回 Top-K + CrossEncoder 精排的级联方案，封装 match/search/merge 接口，支持模型缺失时显式降级。
- 结果：BiEncoder F1(w) 0.6685；CrossEncoder Acc 0.7000（同批 200 条）；BM25 F1(w) 0.6252；检索 Hit@10 0.9412，CrossEncoder rerank 后 MRR 0.8480。
