# 作业结论：LCQMC → AFQMC 域迁移

> 主线：BiEncoder 召回 + CrossEncoder 精排 + 阈值重标  
> 设定：通用域 LCQMC（`train_sample_30k`）训练，金融域 AFQMC `validation`（4,316 条）评测  
> 配置：4 层 BERT / 3 epoch / batch 32 / seed 42 / tag=`lcqmc2afqmc`

## 1. 代码改了什么（为什么原来不够）

原来 loader 写死 `data_dir/train.jsonl` + `validation.jsonl`：

- LCQMC 训练文件叫 `train_sample_30k.jsonl`，没有 `train.jsonl`
- 域迁移时 train / val 分属两个目录，单靠 `--data_dir` 不够

最小改动：

1. `common/data.py`：增加 `_resolve_split_path`，三个 loader 支持 `train_file` / `val_file`
2. `biencoder/train.py`、`crossencoder/train.py`：透传 `--train_file` / `--val_file`（已有 `--tag`）
3. `biencoder/evaluate.py`、`crossencoder/evaluate.py`：支持 `--data_file`；tag 可从 checkpoint 回退

默认行为不变，原 AFQMC 命令仍可直接跑。

## 2. 怎么跑

```bash
cd code

python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 \
  --train_file data/lcqmc/train_sample_30k.jsonl \
  --val_file data/afqmc/validation.jsonl \
  --tag lcqmc2afqmc

python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 \
  --train_file data/lcqmc/train_sample_30k.jsonl \
  --val_file data/afqmc/validation.jsonl \
  --tag lcqmc2afqmc

python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_lcqmc2afqmc_best.pt \
  --data_dir data/afqmc --search_threshold

python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc2afqmc_best.pt \
  --data_dir data/afqmc
```

## 3. 同域 vs 跨域对比（AFQMC validation）

| 方法 | 设定 | Acc | F1(w) | F1(正例) | 阈值 |
|---|---|---:|---:|---:|---:|
| BiEncoder-Cosine | 同域 AFQMC（课堂日志） | 0.6830 | 0.6685 | **0.4144** | **0.55** |
| BiEncoder-Cosine | 跨域 LCQMC→AFQMC | 0.6307 | 0.6206 | **0.3504** | **0.79** |
| CrossEncoder | 同域 AFQMC（课堂日志） | 0.6863 | 0.6620 | **0.3760** | argmax |
| CrossEncoder | 跨域 LCQMC→AFQMC | 0.6467 | 0.6299 | **0.3446** | argmax |

差值（跨域 − 同域）：

- BiEncoder：F1(正例) **−6.4pp**，F1(w) −4.8pp；阈值 **0.55 → 0.79**
- CrossEncoder：F1(正例) **−3.1pp**，F1(w) −3.2pp

## 4. 结论（可写进作业）

1. **通用域语义能部分迁移到金融匹配，但正例 F1 明显掉点**：说明金融问句表述/术语分布与 LCQMC 有差距，生产上更需要域内数据。
2. **换域后阈值必须重标**：同域 Cosine 最优阈值约 0.55，跨域被抬到 0.79。沿用旧阈值会系统性偏判。
3. **主线形态不变**：仍是 BiEncoder 做可预计算召回，CrossEncoder 做交互精排；本次验证的是「数据入口可跨库 + 阈值随域漂移」。
4. **不均衡口径**：AFQMC 负例约 69%，必须同时看 Acc / F1(w) / F1(正例)，不能只报 Acc。

## 5. 产物清单

| 文件 | 说明 |
|---|---|
| `outputs/checkpoints/biencoder_cosine_lcqmc2afqmc_best.pt` | Bi 跨域最优 ckpt（含 threshold=0.79） |
| `outputs/checkpoints/crossencoder_lcqmc2afqmc_best.pt` | Cross 跨域最优 ckpt |
| `outputs/logs/biencoder_cosine_lcqmc2afqmc_{train,steps,eval,console}.*` | Bi 训练/评测日志 |
| `outputs/logs/crossencoder_lcqmc2afqmc_{train,steps,eval,console}.*` | Cross 训练/评测日志 |
