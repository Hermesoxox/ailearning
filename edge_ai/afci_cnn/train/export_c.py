"""把量化参数 / 测试向量 / 配置导出为 F28P55 固件可直接 #include 的 C 头文件。"""
import os
import numpy as np
import config as C

F28_DIR = os.path.join(os.path.dirname(__file__), "..", "f28p55")


def _c_array(name, arr, ctype):
    arr = np.asarray(arr).ravel()
    body = ", ".join(str(int(v)) for v in arr)
    return "static const %s %s[%d] = {%s};\n" % (ctype, name, arr.size, body)


def write_config_header(path=None):
    path = path or os.path.join(F28_DIR, "afci_cnn_config.h")
    s = """/* 自动生成：由 train/config.py 同步，请勿手改。*/
#ifndef AFCI_CNN_CONFIG_H
#define AFCI_CNN_CONFIG_H

#define AFCI_INPUT_LEN   %d
#define AFCI_NUM_CLASSES %d

#define AFCI_C1_FILTERS  %d
#define AFCI_C1_KERNEL   %d
#define AFCI_C1_STRIDE   %d
#define AFCI_C2_FILTERS  %d
#define AFCI_C2_KERNEL   %d
#define AFCI_C2_STRIDE   %d

#define AFCI_L1_LEN      %d
#define AFCI_L2_LEN      %d

/* 归一化: 0=meanstd */
#define AFCI_NORM_MEANSTD 1
#define AFCI_NORM_EPS    %0.9ef

#endif
""" % (C.INPUT_LEN, C.NUM_CLASSES,
       C.C1_FILTERS, C.C1_KERNEL, C.C1_STRIDE,
       C.C2_FILTERS, C.C2_KERNEL, C.C2_STRIDE,
       C.L1_LEN, C.L2_LEN, C.NORM_EPS)
    with open(path, "w") as f:
        f.write(s)
    return path


def write_weights_header(qp, path=None):
    path = path or os.path.join(F28_DIR, "afci_cnn_weights.h")
    lines = ["/* 自动生成：CNN int8 权重与定点 requant 参数。*/",
             "#ifndef AFCI_CNN_WEIGHTS_H",
             "#define AFCI_CNN_WEIGHTS_H",
             "#include <stdint.h>",
             "",
             "/* 输入定标：device 端 xq = round(x_norm / AFCI_SX0) */",
             "#define AFCI_SX0 %0.9ef" % qp["Sx0"],
             "",
             _c_array("afci_W1", qp["W1q"], "int8_t"),
             _c_array("afci_b1", qp["b1q"], "int32_t"),
             "#define AFCI_M1_MULT  %d" % qp["m1_mult"],
             "#define AFCI_M1_SHIFT %d" % qp["m1_shift"],
             "",
             _c_array("afci_W2", qp["W2q"], "int8_t"),
             _c_array("afci_b2", qp["b2q"], "int32_t"),
             "#define AFCI_M2_MULT  %d" % qp["m2_mult"],
             "#define AFCI_M2_SHIFT %d" % qp["m2_shift"],
             "",
             "#define AFCI_MG_MULT  %d" % qp["mg_mult"],
             "#define AFCI_MG_SHIFT %d" % qp["mg_shift"],
             "",
             _c_array("afci_Wd", qp["Wdq"], "int8_t"),
             _c_array("afci_bd", qp["bdq"], "int32_t"),
             "",
             "#endif",
             ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def write_testvec_header(xq_int8, expected_logits, path=None):
    """xq_int8:(N,1,L) 或 (N,L)；expected_logits:(N,O)。导出多条测试向量。"""
    path = path or os.path.join(F28_DIR, "afci_cnn_testvec.h")
    xq = np.asarray(xq_int8).reshape(len(xq_int8), -1).astype(np.int32)
    lg = np.asarray(expected_logits).reshape(len(xq_int8), -1).astype(np.int64)
    cls = lg.argmax(axis=1).astype(np.int32)
    lines = ["/* 自动生成：主机端逐位验证用测试向量（多条，覆盖两类）。*/",
             "#ifndef AFCI_CNN_TESTVEC_H",
             "#define AFCI_CNN_TESTVEC_H",
             "#include <stdint.h>",
             "#define AFCI_TEST_COUNT %d" % len(xq),
             _c_array("afci_test_input", xq, "int8_t"),
             _c_array("afci_test_expected_logits", lg, "int32_t"),
             _c_array("afci_test_expected_class", cls, "int32_t"),
             "#endif",
             ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def write_rawvec_header(raw_i16, expected_class, path=None):
    """raw_i16:(N,L) int16 原始采样窗（含任意增益/偏置）；用于设备端预处理+推理整链路测试。"""
    path = path or os.path.join(F28_DIR, "afci_cnn_rawvec.h")
    raw = np.asarray(raw_i16).reshape(len(raw_i16), -1).astype(np.int32)
    cls = np.asarray(expected_class).ravel().astype(np.int32)
    lines = ["/* 自动生成：int16 原始采样窗，测试设备端预处理(归一化+量化)+推理整链路。*/",
             "#ifndef AFCI_CNN_RAWVEC_H",
             "#define AFCI_CNN_RAWVEC_H",
             "#include <stdint.h>",
             "#define AFCI_RAW_COUNT %d" % len(raw),
             _c_array("afci_raw_input", raw, "int16_t"),
             _c_array("afci_raw_expected_class", cls, "int32_t"),
             "#endif",
             ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path
