"""AFCI CNN 全局配置（Python 侧唯一真源）。

C 固件里的 afci_cnn_config.h 必须与本文件保持一致；train.py 会自动核对/生成。
"""

# ---- 输入窗 ----
INPUT_LEN = 256          # 每次推理的样本数（在原始采样率下连续取 INPUT_LEN 点）
NUM_CLASSES = 2
CLASS_NAMES = ["normal", "arc"]   # 0 = 正常, 1 = 拉弧

# ---- 归一化（设备端必须完全一致）----
# 'meanstd'：去均值后除以标准差 -> 幅值/负载无关，对拉弧最稳。
NORM = "meanstd"
NORM_EPS = 1e-6

# ---- CNN 结构（NPU/嵌入式友好：小卷积 + 步长降采样 + 全局平均池化）----
C1_FILTERS, C1_KERNEL, C1_STRIDE = 8, 9, 2
C2_FILTERS, C2_KERNEL, C2_STRIDE = 16, 7, 2

# ---- 量化（对称 int8，逐张量）----
QUANT_BITS = 8
# 输入激活定标时的裁剪范围（meanstd 归一化后基本落在 ±ACT_CLIP 内）
ACT_CLIP = 8.0

# ---- 采集（仅用于切窗/合成数据，默认值，按你的实际改）----
DEFAULT_FS = 1_000_000   # Hz
MAINS_FREQ = 50          # Hz


def conv_out_len(l, k, s):
    return (l - k) // s + 1


L1_LEN = conv_out_len(INPUT_LEN, C1_KERNEL, C1_STRIDE)
L2_LEN = conv_out_len(L1_LEN, C2_KERNEL, C2_STRIDE)
