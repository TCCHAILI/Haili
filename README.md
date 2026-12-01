\# HAILI



Candidate-specific reliability assessment for 3-D ellipsoid fitting.



给定一组三维点云与多个拟合器给出的候选椭球，输出每个候选的几何可信概率，

用于在真实椭球未知的情况下判断哪个拟合结果可以信赖。



\## 安装



pip install -r requirements.txt



\## 快速开始



python 11\_Reproduction/verify\_archive.py

python 11\_Reproduction/reproduce\_predictions.py



\## 完整复现



见 11\_Reproduction/RUN\_GUIDE\_CN.md



\## 数据



完整 27,000 case 数据集体积较大（约 0.9 GB），不随仓库分发。



\## 正式版本



\- 方法：HAILI-Core12（12 维诊断特征：4 残差 + 2 候选几何 + 4 方向覆盖 + 2 几何距离）

\- 概率校准：Isotonic

\- 模型来源：20261127\_190151\_full

\- 开发环境：Python 3.14.0rc3，见 environment.txt



\## 许可



见 LICENSE

