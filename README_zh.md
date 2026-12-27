# 人类视觉 fMRI 响应中持久环所含的空间信息

本文对应 R12 稿件 *Spatial Information in Persistent Loops of Human Visual fMRI Responses*。仓库包含 3 幅图、3 张正文表和 8 张附录表使用的分析代码、脑区时间序列和派生结果。

## 查看论文结果

- [全部 11 张表格](tables/) 和 [3 张论文原图](figures/reference/) 可直接打开。[结果索引](RESULTS.md) 按论文章节列出输入与计算脚本。
- [表 2](tables/Table_2.csv) 对应 StudyForrest 的 10 名留出参与者。[表 3](tables/Table_3.csv) 对应 CNeuroMod 的 4 名参与者，涵盖 22 场圆环扫描。两表都列出 4、6、8 秒的延迟条件。半径优势等于等时间弧距减等半径弧距，正值表示同半径的匹配更近。
- [补充分析](analysis/) 包括端点检验、配对解码差异、血流动力学模拟、反向扫描匹配、1,999 次角度重排和跨场次验证。
- [复核记录](VALIDATION.md) 和 [数据来源与使用条件](SOURCES.md) 说明复现范围。两套数据中相同的参与者编号代表不同的人。读取编号时请保留前导零。

## R12 的结果与复算

- [表 A.4](tables/Table_A4.csv) 的 20 项比较均列出区间、原始 p 值和 Holm 校正值。[推断记录](appendix/results/a4/A4_inference.csv) 区分了校正范围和事后补算项目。第 4.3 节的[六项校准比较](followup/three_neighbour_followup/paired_tests.csv)单独校正。
- [表 B.1](tables/Table_B1.csv) 中，发现组逐人留一，每次用其余 4 人训练。留出组 10 人使用全部 5 人训练的模板。
- [全帧结果](appendix/results/Table_B4_full_frame.csv) 对应摘要。30 次楔形扫描中，17 次获得覆盖 80 帧的坐标，15 次相位一致性通过 Holm 校正。另 13 次仅在校正时按 p = 1 计入。
- [表 B.4](tables/Table_B4.csv) 的事后分析在相同中点保留各次扫描最大连通分量内的 75–80 帧，单独校正后 28/30 显著。可查阅[逐帧保留记录](appendix/results/b4/frame_mask.csv)和[复算说明](appendix/README.md)。

## 本地复现

使用 Python 3.11，在仓库根目录运行以下命令。校验无需第三方库，安装依赖后可离线运行。每次使用新的输出目录。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all --out reproduced
```

| 命令 | 用途 |
| --- | --- |
| `python reproduce.py appendix --out appendix_check` | 重算 A.4、B.1、B.4，核对全帧与最大连通分量两套结果 |
| `python reproduce.py tables --out table_check` | 从归档数据重新导出并核对 11 张表 |
| `python reproduce.py supplement --out ring_check` | 重跑补充分析和模拟，用新结果计算表 2、3 |
| `python reproduce.py figures --out figure_check` | 绘制三幅图并核对数据，详见[图形环境](figures/README.md) |
| `python reproduce.py analysis --out analysis_check` | 数值分析、补充实验和全部表格 |

## 数据目录和复现范围

| 目录 | 内容 |
| --- | --- |
| visual/replication15 | StudyForrest 的 30 场楔形扫描、发现组与留出组、解码和模型组合 |
| visual/cneuromod_retinotopy_external | CNeuroMod 的 22 场楔形扫描、刺激时钟和跨研究迁移 |
| rings、radial_distance、ring_phase | StudyForrest 的 30 场圆环扫描、几何比较、半径解码和跨方向分析 |
| followup | 隐藏角度后的相位检验和三近邻校准 |
| cycles | 2、3、5 圈训练下的六模型比较和同阶傅里叶对照 |
| analysis/study、analysis/checks | 延迟敏感性、反转、锁定解码比较、角度重排和统计量 |
| analysis/hrf | 血流动力学模拟、核函数、质心、重复试验和指标校验 |
| analysis/external | CNeuroMod 的 22 场圆环扫描、刺激时间、跨场次拟合及分人结果 |

主流程从脑区信号和已核验的中间结果开始。单帧解码器沿用历史锁定参数，训练圈数基准会重新拟合。CNeuroMod 的楔形实验采用迁移模型，圆环实验逐人重新拟合。原始影像预处理、历史模型搜索和受第三方条款约束的刺激材料不在离线流程内。
