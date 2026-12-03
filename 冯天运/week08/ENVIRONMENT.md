# 实验环境

- Windows PowerShell、Python 3.12、PyTorch 2.5.1+cpu、Transformers 4.56.2、scikit-learn 1.9.1。
- 实验机为 Intel Core i5-13400，当前 Python 的 `torch.cuda.is_available()` 为 `False`。本次按 CPU 预算运行。
- 复用原环境，作业模型和数据只访问本地。验证命令为 `python -B -c "import torch, transformers, sklearn;print(torch.__version__,torch.cuda.is_available(),transformers.__version__,sklearn.__version__)"`。
- 主课程目录无 Git 元数据。Week07 部分作业文档有 TSD 文件头，参考目录结构及可读的 Week06 作业说明。
- 本地 `bert-base-chinese` 的配置默认以 tuple 返回隐藏状态。前向时显式传 `return_dict=True`，与默认 RoBERTa 的输出读法统一。可用 `--base bert-base-chinese` 做小样本前向与反传验证。
