# AFCI 拉弧检测 CNN —— 训练 + F28P55 实时部署

用 1D-CNN 对 AFCI 负载电流做 **arc（拉弧）/ normal（正常）** 二分类，并部署到
**TMS320F28P55x** 上实时运行。F28P55x 是 TI 首款内置 **NPU（神经网络加速器）** 的 C2000
实时 MCU，电弧故障检测正是其主打用例。

本工程提供两层保障：

1. **纯 C int8 推理引擎**（`f28p55/afci_cnn.c`）——无动态内存、无浮点依赖、不依赖任何
   外部库，已在主机上用 gcc 与训练侧 NumPy **逐位对比验证通过**。这保证烧到板子上能
   *一次跑通*，即使你暂时不用 NPU。
2. **NPU 加速路径**（见下文）——把同一个量化模型交给 TI 的 NPU 编译器，推理再快一个量级。

---

## 目录结构

```
edge_ai/afci_cnn/
├── train/                     # Python 训练侧（纯 NumPy，无需 TensorFlow）
│   ├── config.py              # ★唯一真源：输入长度/结构/量化参数
│   ├── data.py                # 读 csv/txt、切窗、归一化、合成数据
│   ├── cnn_numpy.py           # 1D-CNN 前向/反向/Adam 训练
│   ├── quantize.py            # int8 后量化 + 与设备端逐位一致的整数推理
│   ├── export_c.py            # 导出 C 头文件 + 测试向量
│   └── train.py               # 主入口：训练→量化→导出
└── f28p55/                    # 设备端 C（可移植，亦可主机编译验证）
    ├── afci_cnn_config.h      # 由 config.py 同步（自动生成）
    ├── afci_cnn_weights.h     # int8 权重 + 定点参数（自动生成）
    ├── afci_cnn_testvec.h     # 逐位测试向量（自动生成）
    ├── afci_cnn_rawvec.h      # 原始 int16 窗测试向量（自动生成）
    ├── afci_cnn.c/.h          # int8 CNN 推理引擎（已逐位验证）
    ├── afci_preproc.c/.h      # int16→归一化→int8 预处理
    ├── afci_runtime.c/.h      # ADC 环形缓冲 + 满窗调度 + 投票去抖
    ├── main_f28p55.c          # 实时主程序模板（driverlib 风格）
    ├── pc_test.c              # 主机端：引擎逐位验证
    ├── pc_pipeline_test.c     # 主机端：预处理+推理整链路验证
    └── Makefile               # make test 一键验证
```

---

## CNN 结构（小、快、NPU 友好）

```
输入  1 × 256  (一个分析窗，原始采样率下连续取 256 点)
 → Conv1d(8, k=9, s=2)  + ReLU   → 8 × 124
 → Conv1d(16, k=7, s=2) + ReLU   → 16 × 59
 → GlobalAvgPool                 → 16
 → Dense(2)                      → logits（argmax 得类别）
```

约 **6.2 万次 MAC/推理**。所有结构参数都在 `train/config.py`，改完重训即可，C 头会自动同步。

特征学习思路：拉弧在负载电流上的痕迹（过零平肩、随机高频毛刺、周期间不重复）会被卷积核
自动学到；输入做**逐窗去均值/除标准差**归一化，使结果与负载大小无关。

---

## 用法

### 1) 训练 + 导出（在你的电脑上）

```bash
cd edge_ai/afci_cnn/train
pip install -r requirements.txt          # 只需 numpy

# 先用合成数据自检整条流水线（无需真实数据）
python3 train.py --synthetic

# 用你的真实数据（包含「钨球头」「铜球头」两个文件夹的上层目录）
python3 train.py --data /Users/你的用户名/Downloads
```

按文件名/子文件夹自动打标签：含 `arc/弧/拉弧/故障`→拉弧，含 `normal/正常/负载`→正常；
材质 `钨/tungsten`、`铜/copper` 自动识别。命名不同就改 `data.py` 顶部关键词。

训练完会在 `f28p55/` 下生成/更新 4 个头文件。命令行会打印 float 与 int8 的验证准确率
（两者应一致，说明量化无损）。

### 2) 主机端逐位验证（强烈建议，确保「一次跑通」）

```bash
cd ../f28p55
make test
```

应输出：引擎 `[PASS] C 引擎与 Python 逐位一致`，整链路 `[PASS] 8/8 正确`。
（合成数据下两类完全分开，float/int8 准确率均 100%。）

### 3) 部署到 F28P55（CCS + C2000Ware）

1. 新建 F28P55x 的 CCS 工程（基于 C2000Ware 的 driverlib 模板）。
2. 把 `f28p55/` 下的 `afci_*.c / afci_*.h` 加入工程，`main_f28p55.c` 作为主程序
   （或把其中的 ADC/ePWM/GPIO 配置并入你已有的 main）。
3. 改 `main_f28p55.c` 里标 `★TODO` 的地方：ADC 通道、ePWM 周期（= 采样率 Fs）、告警 GPIO。
4. 编译烧录。`afci_*` 推理代码无需改动——它已被逐位验证。

实时数据流：ePWM 触发 ADC → 中断里 `afci_rt_on_sample()` 存点 → 满 256 点后主循环
`afci_rt_poll()` 自动做预处理+推理 → 连续 `AFCI_VOTE_N`(默认3)个窗判为 arc 才输出告警（去抖）。

---

## 运行时间与吞吐

- **MAC 数**：约 6.2 万/推理。
- **纯 CPU（150 MHz，本工程的 C 引擎）**：约 0.1~0.3 ms/推理量级（请在板上实测）。
- **F28P55 NPU 加速**：通常再快约一个数量级（数十 µs 量级）。
- 一个窗在 Fs=1 MHz 下覆盖 256 µs 数据。若“每个窗都推理”要求 < 256 µs/次，用 NPU 最稳；
  纯 CPU 可“每 N 个窗推理一次”或下调 `INPUT_LEN`/`filters`/增大 `stride` 来满足实时。

**让它更快的调节项**（都在 `train/config.py`，改完重训+重新 `make test`）：
减小 `INPUT_LEN`、增大 `C1_STRIDE/C2_STRIDE`、减少 `C1_FILTERS/C2_FILTERS`、缩短卷积核。

---

## NPU 加速路径（可选，最快）

本工程默认的纯 C 引擎已可实时；若要榨干速度，用 F28P55 的 NPU：

1. 把训练好的模型导成 **TFLite int8**（用同样的归一化与代表数据集做量化），或直接用 TI
   **Model Composer / C2000 NPU 工具链**（C2000Ware 提供）把模型编译成 NPU 可执行的 C。
2. TI 工具会生成一个推理函数（输入/输出为 int8 张量）。
3. 在 `afci_runtime.c` 里把 `afci_cnn_infer(...)` 换成该 NPU 推理函数即可——预处理
   （`afci_preproc.c`）和调度（环形缓冲/投票）保持不变。

> 关键：NPU 版本的输入量化与归一化必须和 `afci_preproc.c` 完全一致，否则精度会掉。
> 本工程把归一化/量化集中在一处正是为此。

---

## 一致性保证（为什么能“一次跑通”）

“训练对、上板错”几乎都源于**预处理或量化在两端不一致**。本工程消除了这一风险：

- 归一化（去均值/除标准差）在 `data.py` 与 `afci_preproc.c` 用同一公式。
- int8 量化与定点 requant（`mult/shift` + RoundingDivideByPOT）在 `quantize.py` 与
  `afci_cnn.c` 用同一整数公式 → 主机端 `make test` 已证明**逐位相同**。
- 结构/长度参数只有一处真源 `config.py`，C 头自动生成同步。

所以只要 `make test` 通过、ADC 接线/采样率配置正确，板上行为与你训练时一致。

---

## 在真实数据上的下一步

先 `--synthetic` 跑通，再换 `--data` 用真实钨/铜数据训练。如果准确率不够或想更快，把
命令行里的 float/int8 准确率发我，我帮你调结构、量化或迁到 NPU。也可以先用同目录
`matlab/afci` 的经典算法快速看两类是否线性可分，再决定 CNN 规模。
