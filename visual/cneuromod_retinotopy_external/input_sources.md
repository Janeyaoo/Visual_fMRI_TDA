# CNeuroMod 外部时序来源

本实验只取 retinotopy.timeseries 中四位公开参与者的 Schaefer-1000、7 网络脑区时序。固定 Git 提交为 `59594f9b3a9a2a5bf02d129572509dde16b6bb13`。通过作者目录里的 git-annex 对象键在 CONP 的公开 HTTPS RIA 仓库取回四份 HDF5，输入合计 50,538,986 字节。每份数据均与作者发布的 MD5、大小一致。inputs.csv 还给出了本次实际文件的 SHA-256 和永久来源。四位参与者公开授权 CC0。[作者目录](https://github.com/courtois-neuromod/retinotopy.timeseries/tree/59594f9b3a9a2a5bf02d129572509dde16b6bb13/timeseries/schaefer1000) · [公开许可与访问](https://docs.cneuromod.ca/contents/access.html)

sub-01、sub-02、sub-05 均有第 1–6 次楔形扫描，sub-03 有第 2–6 次，共 23 次。HDF5 按 `ses-XXX/ses-XXX_task-wedges_timeseries` 存储，每次为 202 × 1,000 的 float32 矩阵。四份数据的所有楔形扫描、全部 1,000 列均为有限值且具有非零时间方差。作者交付的数据已做预处理，体素时序先去噪并样本 z 标准化，再做按分区的空间平均。扫描内各脑区时序均值绝对值低于 0.00004，各次扫描的脑区标准差中位数介于 0.580 与 0.655。四个文件同时含有其他视觉映射扫描，分析只读取楔形任务键。[任务与各次刺激设计](https://docs.cneuromod.ca/datasets/retinotopy.html)

实际提取脚本指定 `schaefer1000_algo` 并从 fMRIPrep 的 MNI152NLin2009cAsym 空间读取。作者源代码使用 5 mm 空间平滑和 `zscore_sample`，`simple+gsr` 配置指定以 Nilearn 的 simple 去混杂方案另加全脑信号；项目文档列出高通、24 项头动、白质及脑脊液平均信号。体素标准化后用 NiftiLabelsMasker 对个体掩膜中的每个非零脑区标签求均值。故统一脑区名称后可向冻结模型传递帧级模式；外部数据的扫描仪、模板空间和去噪方式与发现研究仍有差别。不能对接近零均值的时序重复原数据的百分信号归一化。[固定提取脚本](https://github.com/courtois-neuromod/retinotopy.timeseries/blob/59594f9b3a9a2a5bf02d129572509dde16b6bb13/code/run_extract_schaefer1000.sh) · [固定提取实现](https://github.com/courtois-neuromod/cneuromod_extract_tseries/blob/ae310a53e035b15bf9936edf6683ae778620d5c0/timeseries/extract.py) · [预处理与混杂说明](https://docs.cneuromod.ca/contents/timeseries.html)

外部研究的运行结构与原训练任务不同。作者单次楔形扫描内有顺逆两种旋转方向；实际刺激相位由外部研究自身的演示记录确定。fMRIPrep 固定提交为 `06ff96de2247b09fa1764311d7e409fe456ecb1e`。该数据提取器会将 Nilearn 返回的样本掩膜送入体素时间序列提取。逐运行的扫描时刻、切片时刻与非稳态处理可以通过 `python fetch.py DATA --audit-clock` 从官方来源复核，结果写入 source_clock_metadata.csv。[原预处理资料](https://github.com/courtois-neuromod/retinotopy.fmriprep/tree/06ff96de2247b09fa1764311d7e409fe456ecb1e)

23 张作者原始混杂表各 202 行，全部通过原始 annex MD5 校验，均没有标记为非稳态的行。HDF5 所有 202 行对应原始 fMRIPrep 行，提取过程中无额外删帧。全部 23 次侧车中的 TR 为 1.49 秒且已校正切片时间；13 次的 StartTime 为 0.686 秒，另 10 次为 0.685 秒。扫描仪在保存 BIDS 之前处理的预扫描与 HDF5 提取阶段分开，扫描器和刺激电脑之间的时刻对应以呈现记录为准。
