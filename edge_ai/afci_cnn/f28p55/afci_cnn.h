/* AFCI 1D-CNN int8 推理引擎（可移植 C，亦可直接编进 F28P55 工程）。
 *
 * 与训练侧 quantize.py 的 quant_infer 逐位一致。
 */
#ifndef AFCI_CNN_H
#define AFCI_CNN_H

#include <stdint.h>
#include "afci_cnn_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 对一个长度为 AFCI_INPUT_LEN 的 int8 输入做推理。
 *   input  : 量化后的输入窗（preproc 产出）
 *   logits : 输出每类的 int32 logits（可传 NULL 表示不需要）
 * 返回：预测类别索引（0=normal, 1=arc）。
 */
int afci_cnn_infer(const int8_t *input, int32_t *logits);

#ifdef __cplusplus
}
#endif

#endif /* AFCI_CNN_H */
