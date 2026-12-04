# Week08 句对匹配作业规则

- 目标：使用 LCQMC 训练 BiEncoder 和 CrossEncoder，并在相同留出集上对比两者，另做 AFQMC 跨域评估。
- 本目录保存 Python 源码、数据副本、默认基模、运行说明和实测产物。文件用 UTF-8，Python 使用 snake_case。可从上级 `pretrain_models/` 选择其他基模。
- 作业自有代码与数据放在本目录，输出在 `outputs/<run>/`，每次运行指定新目录。过程文件用系统临时目录，正式结果随作业保留。
- 验证数据拆分、模型训练、checkpoint 恢复及单句对推理。仅用 LCQMC validation 选模型和阈值。
- 完成实验后同步更新 README、REPORT 与 ROADMAP。课程原文件仅用于参考和读取数据副本。
