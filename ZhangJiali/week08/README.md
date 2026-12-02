# Week 08 文本匹配练习

## 练习内容

本练习把原项目的 AFQMC 数据替换为 LCQMC。训练集使用 2,000 条，验证集使用 500 条，因此可以较快走完训练和评估流程。

两种模型使用同一个 `bert-base-chinese` 基模。BiEncoder 分别编码两句话，再计算余弦相似度；CrossEncoder 把两句话拼接后一起编码，再完成二分类。

## 运行环境

- Python：`E:\Anaconda3\envs\BDpy312\python.exe`
- 设备：本地 NVIDIA GPU
- 基模：`F:\BaiduNetdiskDownload\BDCourse\week4-语言模型\bert-base-chinese`

## 运行方法

在本目录打开 PowerShell，然后执行：

```powershell
.\run.ps1
```

也可以分别训练：

```powershell
E:\Anaconda3\envs\BDpy312\python.exe train.py --mode bi --model_path F:\BaiduNetdiskDownload\BDCourse\week4-语言模型\bert-base-chinese
E:\Anaconda3\envs\BDpy312\python.exe train.py --mode cross --model_path F:\BaiduNetdiskDownload\BDCourse\week4-语言模型\bert-base-chinese
```

## 结果说明

训练结果保存在 `outputs` 目录。`bi_result.json` 和 `cross_result.json` 记录损失、耗时和验证指标，两个 `.pt` 文件保存模型参数。

这次练习只训练 1 个 epoch，并且只加载 BERT 的前 2 层。配置的重点是完整体验数据读取、训练、验证和模型保存流程。
