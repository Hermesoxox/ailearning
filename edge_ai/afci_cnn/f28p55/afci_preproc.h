/* 采集窗预处理：int16 ADC 原始样本 -> 归一化 -> int8（喂给 CNN 引擎）。
 * 与训练侧 data.normalize_window + quantize.quantize_input 保持一致。
 * F28P55 带 32 位 FPU，这里用 float 计算均值/标准差，开销很小。
 */
#ifndef AFCI_PREPROC_H
#define AFCI_PREPROC_H

#include <stdint.h>
#include "afci_cnn_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* raw: 长度 AFCI_INPUT_LEN 的原始采样；out: 长度 AFCI_INPUT_LEN 的 int8 输出。 */
void afci_preproc(const int16_t *raw, int8_t *out);

#ifdef __cplusplus
}
#endif

#endif
