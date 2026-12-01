# HAILI-Core12

可移动的 Core12 实验代码包。正式方法为十二维几何增强特征：Core10 十维诊断 + ODR + Radial。

## 数据

将 v12 数据放在以下任一位置（移动文件夹时可一起带走）：

- `HAILI12/data/20261124_102052_a65391/`
- `HAILI12/20261124_102052_a65391/`
- 与 `HAILI12/` 同级的 `20261124_102052_a65391/`

也可用 `--dataset <path>` 或环境变量 `HAILI_DATASET=<path>` 指定。

## 运行

```bash
cd HAILI12
python -m unittest discover -s tests
python -m core12.reproduce --mode quick                         # 小规模端到端检查
python -m core12.reproduce --mode full --seed 20261126 --n-jobs 8 --bootstrap-reps 5000
python -m core12.reproduce --audit-odr                          # 仅 ODR 数值审核
python -m core12.reproduce --validate-only                      # 仅数据/模型校验
python -m core12.reproduce --evaluate-only --run-dir <run-dir>  # 加载模型重新评估
python -m core12.reproduce --mode full --resume --run-dir <run-dir>
```

正式复现结果写入 `results/HAILI_Core12_Reproduction/YYYYMMDD_HHMMSS_<run-id>/`，
只有完整成功的 full 运行才会更新 `latest.json`。旧的 `HAILI_FeatureFusion/` 与
`HAILI/haili` 历史归档不会被覆盖。

## 目录

- `core12/`：统一特征入口、训练、评估、归档、CLI
- `tests/`：Core12 质量测试
- `docs/FEATURE_AUDIT.md`：特征定义与冗余审计
- `paths.py`：可移动数据路径解析
- `run.py`：顶层入口

## 说明

`--model core10/core14/td4d` 仅作开发消融保留；正式方法与默认入口均为 `core12`。
