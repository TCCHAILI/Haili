# HAILI-Core12 归档复现指南

所有命令均在归档根目录执行；脚本只使用归档内部相对路径。

## 1. 验证归档

```bash
python 11_Reproduction/verify_archive.py
```

可选快速哈希抽样：

```bash
python 11_Reproduction/verify_archive.py --sample-hashes 200
```

## 2. 复现预测（不重训）

默认在 VALIDATION 抽取 5 个 case，用归档内原始数据重新计算 Core12 特征并加载正式模型预测：

```bash
python 11_Reproduction/reproduce_predictions.py
```

扩大样本：

```bash
python 11_Reproduction/reproduce_predictions.py --split TEST --case-limit 20
```

## 3. 复现实验表格

```bash
python 11_Reproduction/reproduce_experiments.py --reps 5000
```

快速核验 delta：

```bash
python 11_Reproduction/reproduce_experiments.py --reps 200
```

## 4. 复现论文图

```bash
python 11_Reproduction/reproduce_figures.py
```

## 5. 可选从零训练

默认仅做小规模冒烟，输出写入 `11_Reproduction/smoke_outputs/`，不会覆盖正式模型：

```bash
python 11_Reproduction/retrain_core12.py
```

完整 750 树复现（本次归档验收未执行）：

```bash
python 11_Reproduction/retrain_core12.py --full
```

## 正式版本说明

- 正式方法：HAILI-Core12
- 正式概率：Isotonic
- 正式模型来源：`20261127_190151_full`
- 最终统计修正：`20261127_204345_stats-fix`
- 本次归档不重新训练、不重新选择模型、不修改数据或标签
