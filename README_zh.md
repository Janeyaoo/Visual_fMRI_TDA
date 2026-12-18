# 视觉 fMRI 与持续同调研究复现包

本包包含正文与附录所用的脑区时间序列、统计结果、模型、分析和绘图代码。数据来源与使用条件见 [SOURCES.md](SOURCES.md)。

## 查看结果

- [九张表的 CSV](tables/) 按正文 Table 1、附录 A.1–A.4 和 B.1–B.4 编号。每行保留模型、队列、旋转方向或参与者等信息。打开 CSV 时把受试者编号作为文本读取。
- [三张论文原图](figures/reference/) 可直接打开。figures/fig1、fig2、fig3 各自包含绘图代码和输入。图 3 的脚本沿用早期名称 plot_figure4.py。
- [结果索引](RESULTS.md) 逐项列出图表、结果段落和相关源文件。[验证记录](VALIDATION.md) 说明实测范围与限制。

## 本地复现

解压后在文件夹内打开终端。以下为 macOS 或 Linux 命令。仅做文件校验时，执行第三行即可。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all --out reproduced
```

只需要表格时把 all 换成 tables，只重画三张图用 figures，只复算数值和表格用 analysis。每次指定新的输出目录，避免覆盖已有结果。安装完依赖后，主流程可离线运行。

## 读懂目录

| 目录 | 内容 |
|---|---|
| visual/replication15 | StudyForrest 的 30 次楔形扫描、发现组与留出组、位置解码、调优模型和混合模型 |
| visual/cneuromod_retinotopy_external | CNeuroMod 的 22 次外部验证扫描、刺激时钟与跨研究预测 |
| rings | 30 次圆环扫描、楔形与圆环几何比较、半径解码 |
| radial_distance、ring_phase | 径向距离相关性、反转方向后半径与时间的比较 |
| followup | 隐藏角度的模板和单次扫描检验、三近邻预测校准 |
| cycles | 2、3、5 圈训练下的六模型比较和同阶傅里叶对照 |

同一编号在两套数据中代表不同的人。StudyForrest 的主要准确率按帧计算，CNeuroMod 先算每个人的平衡准确率再取平均。附录 B.4 中图不连通的扫描保留空值，不能当作零分。

## 共享输入

相同内容只保存一次。复现入口按 shared_inputs.json 在临时目录中还原各分析所需的输入。若要单独运行某个脚本，可先执行 `python reproduce.py prepare --out work`，再进入 work 目录。样本划分、检验方案和历史模型校验值均保留。
