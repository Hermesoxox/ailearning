#include "afci_runtime.h"
#include "afci_preproc.h"
#include "afci_cnn.h"

volatile int16_t afci_rt_buf[2][AFCI_INPUT_LEN];
volatile int      afci_rt_fill   = 0;
volatile int      afci_rt_active = 0;
volatile int      afci_rt_ready  = -1;

static int8_t s_win[AFCI_INPUT_LEN];
static int    s_arc_run = 0;     /* 连续 arc 计数 */

void afci_rt_init(void)
{
    afci_rt_fill = 0;
    afci_rt_active = 0;
    afci_rt_ready = -1;
    s_arc_run = 0;
}

int afci_rt_poll(int *cls, int *confirmed)
{
    int rdy = afci_rt_ready;
    if (rdy < 0)
        return 0;

    /* 复制出就绪缓冲（避免与 ISR 竞争），随即释放 ready 标志 */
    {
        int i;
        const volatile int16_t *src = afci_rt_buf[rdy];
        static int16_t local[AFCI_INPUT_LEN];
        for (i = 0; i < AFCI_INPUT_LEN; i++)
            local[i] = src[i];
        afci_rt_ready = -1;

        afci_preproc((const int16_t *)local, s_win);
        int c = afci_cnn_infer(s_win, 0);

        if (c == 1) { if (s_arc_run < 1000000) s_arc_run++; }
        else        { s_arc_run = 0; }

        if (cls)       *cls = c;
        if (confirmed) *confirmed = (s_arc_run >= AFCI_VOTE_N) ? 1 : 0;
    }
    return 1;
}
