# AFCI 拉弧 / 正常 负载电流分类（MATLAB）

按不同球头材质（钨球头 / 铜球头）采集的 AFCI 负载电流数据，自动把 **arc（拉弧）** 与 **normal（正常）** 两类完全分开。

- 纯基础 MATLAB 实现，**不依赖** Signal / Statistics / Wavelet 等任何工具箱。
- 已在 GNU Octave 上跑通端到端自检（合成数据 AUC=1.0，0 错分）；MATLAB 上同样可直接运行。

## 快速开始

把这个 `afci` 文件夹放到任意位置，在 MATLAB 命令行：

```matlab
cd .../matlab/afci          % 进入本文件夹
cfg = afci_config();        % 取默认参数
cfg.Fs = 1e6;               % ★必须改成你的真实采样率(Hz)！
results = run_afci('/Users/你的用户名/Downloads', cfg);
```

`run_afci` 的第一个参数填那个**同时包含「钨球头」和「铜球头」两个文件夹**的上层目录。
程序会递归扫描其中所有 `.csv / .txt` 波形文件。

> 如果你的 CSV 第一列是时间列（单调递增），程序会自动据此反推真实 `Fs`，可省去手动设置；
> 但若不确定，请务必手动把 `cfg.Fs` 设对，否则所有频域特征都会算错。

### 先验证流水线（可选，强烈建议）

无需真实数据，先用合成数据确认环境正常：

```matlab
afci_selftest        % 生成合成 arc/normal 数据并跑通全流程，应输出「自检通过」
```

## 标签是怎么来的

按**文件名 / 子文件夹名**里的关键词自动打标签（见 `afci_config.m`）：

- 含 `arc / fault / 弧 / 拉弧 / 故障` → 判为 **arc**
- 含 `normal / good / 正常 / 负载` → 判为 **normal**
- 材质：含 `钨 / tungsten` → 钨；含 `铜 / copper` → 铜

如果你的命名不一样，改 `cfg.arcKeywords / cfg.normalKeywords / cfg.matKeywords` 即可。

## 输出

1. 命令行：合并 + 分材质的 **AUC、正确率、平衡正确率、分离度**，以及各特征区分能力排名。
2. 诊断图（4 张子图）：LDA 分数分布、最优两特征散点、各特征 AUC 条形图、混淆矩阵。
3. `afci_features.csv`：每个分析窗的全部特征 + 标签 + 材质，便于复盘。
4. **错分文件清单**：哪些文件被分错了，直接列出路径。

## 算法原理（拉弧在负载电流上的痕迹）

把每条波形切成若干「工频周期窗」，逐窗提取 9 个**幅值/负载无关**的特征：

| 特征 | 含义 | 拉弧时 |
|------|------|--------|
| `hf_ratio` | 高频(> hpCutoff)能量占比 | 偏高 |
| `hf_band_ratio` | 指定高频带能量占比 | 偏高 |
| `hf_kurtosis` | 高频分量峰度（冲激性） | 偏高 |
| `hf_crest` | 高频波峰因数 | 偏高 |
| `shoulder_ratio` | 过零「平肩」/电流停滞 | 偏高 |
| `cycle_var` | 周期间波形不一致度 | 偏高 |
| `hf_zcr` | 高频过零率 | 偏高 |
| `hf_env_cv` | 高频包络变异系数 | 偏高 |
| `spec_flatness` | 谱平坦度（宽带噪声） | 偏高 |

再用 **Fisher 线性判别(LDA)** 把 9 维压成 1 维分数，**自动搜索最佳阈值**分开两类；
文件级结论由该文件所有窗投票得到。

## 实时调参（和我配合的闭环）

这是第一版。在你的真实数据上跑完后，如果还有错分或想把两类间隔拉得更开，把下面这些发我：

1. 命令行输出（各特征 AUC、错分文件清单）；
2. 弹出的诊断图截图；
3. 大致的采样率、每个文件时长。

我据此调整 `afci_config.m` 里的参数（高通截止 `hpCutoff`、高频带 `hfBand`、平肩阈值
`shoulderThreshFrac`、切窗周期数 `cyclesPerWindow` 等）或增删特征，直到 arc / normal 完全分开。

## 文件清单

| 文件 | 作用 |
|------|------|
| `run_afci.m` | 主程序（入口） |
| `afci_config.m` | 全部可调参数 |
| `afci_scan_files.m` | 递归扫描 + 打标签 + 识别材质 |
| `afci_load_signal.m` | 稳健读取 csv/txt（兼容时间列、表头、各种分隔符） |
| `afci_segment.m` | 切工频周期窗 |
| `afci_extract_features.m` | 提取 9 个拉弧特征 |
| `afci_classify.m` | Fisher LDA + 自动阈值 + 评估 + 绘图 |
| `afci_file_decision.m` | 窗投票 → 文件级判决 |
| `afci_write_features.m` | 导出特征 CSV |
| `afci_print_summary.m` | 打印总结与错分清单 |
| `afci_has.m` / `afci_valid_name.m` | MATLAB/Octave 通用小工具 |
| `afci_selftest.m` / `afci_core_test.m` | 自检脚本 |
