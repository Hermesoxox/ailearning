/* 实时运行时：ADC 中断采样 -> ping-pong 缓冲 -> 主循环取窗推理 -> 多窗投票去抖。 */
#ifndef AFCI_RUNTIME_H
#define AFCI_RUNTIME_H

#include <stdint.h>
#include "afci_cnn_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 连续判为 arc 多少个窗才确认为电弧（去抖，降低误报）。可调。 */
#ifndef AFCI_VOTE_N
#define AFCI_VOTE_N 3
#endif

void afci_rt_init(void);

/* 在 ADC ISR 里对每个新样本调用（极轻量：仅存一个数 + 计数）。 */
static inline void afci_rt_on_sample(int16_t s);

/* 主循环轮询：若有满窗则做 preproc+推理，结果写入 *cls，返回 1；否则返回 0。
 * confirmed 输出经投票去抖后的稳定电弧判定（1=确认电弧）。 */
int afci_rt_poll(int *cls, int *confirmed);

/* —— 内部状态（供 inline 使用）—— */
extern volatile int16_t afci_rt_buf[2][AFCI_INPUT_LEN];
extern volatile int      afci_rt_fill;
extern volatile int      afci_rt_active;
extern volatile int      afci_rt_ready;     /* -1=无, 否则=就绪缓冲索引 */

static inline void afci_rt_on_sample(int16_t s)
{
    int a = afci_rt_active;
    afci_rt_buf[a][afci_rt_fill++] = s;
    if (afci_rt_fill >= AFCI_INPUT_LEN)
    {
        afci_rt_ready  = a;          /* 该缓冲已满，交给主循环 */
        afci_rt_active = a ^ 1;      /* 切到另一块继续采 */
        afci_rt_fill   = 0;
    }
}

#ifdef __cplusplus
}
#endif

#endif
