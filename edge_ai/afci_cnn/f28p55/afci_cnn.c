/* AFCI 1D-CNN int8 推理引擎实现。无动态内存、无浮点，适合实时 MCU。 */
#include "afci_cnn.h"
#include "afci_cnn_weights.h"

/* 静态中间缓冲（无 malloc）。占用约 2KB，F28P55 RAM 足够。 */
static int8_t s_r1[AFCI_C1_FILTERS][AFCI_L1_LEN];
static int8_t s_r2[AFCI_C2_FILTERS][AFCI_L2_LEN];
static int8_t s_g[AFCI_C2_FILTERS];

/* RoundingDivideByPOT：就近舍入（半数远离零）的算术右移，与 Python rdpot 一致。 */
static int32_t rdpot(int64_t v, int e)
{
    int64_t bias = (int64_t)1 << (e - 1);
    int64_t r;
    if (v >= 0)
        r = (v + bias) >> e;
    else
        r = -(((-v) + bias) >> e);
    return (int32_t)r;
}

static int8_t clamp8(int32_t v, int32_t lo)
{
    if (v > 127) v = 127;
    if (v < lo)  v = lo;
    return (int8_t)v;
}

/* 通用 1D 卷积 + requant(+ReLU)。x 为 (Cin x Lin)，输出 out 为 (Cout x Lout)。 */
static void conv1d(const int8_t *x, int Cin, int Lin,
                   const int8_t *W, const int32_t *b, int Cout, int K, int stride,
                   int32_t mult, int rshift, int do_relu,
                   int8_t *out, int Lout)
{
    int o, t, ci, k;
    int32_t lo = do_relu ? 0 : -127;
    for (o = 0; o < Cout; o++)
    {
        const int8_t *Wo = W + (long)o * Cin * K;
        for (t = 0; t < Lout; t++)
        {
            int32_t acc = b[o];
            int base = t * stride;
            for (ci = 0; ci < Cin; ci++)
            {
                const int8_t *xc = x + (long)ci * Lin + base;
                const int8_t *wc = Wo + ci * K;
                for (k = 0; k < K; k++)
                    acc += (int32_t)wc[k] * (int32_t)xc[k];
            }
            int32_t yq = rdpot((int64_t)acc * (int64_t)mult, rshift);
            out[(long)o * Lout + t] = clamp8(yq, lo);
        }
    }
}

int afci_cnn_infer(const int8_t *input, int32_t *logits)
{
    int o, t, f, cls;

    /* Conv1 (Cin=1) -> ReLU */
    conv1d(input, 1, AFCI_INPUT_LEN,
           afci_W1, afci_b1, AFCI_C1_FILTERS, AFCI_C1_KERNEL, AFCI_C1_STRIDE,
           AFCI_M1_MULT, AFCI_M1_SHIFT, 1,
           &s_r1[0][0], AFCI_L1_LEN);

    /* Conv2 -> ReLU */
    conv1d(&s_r1[0][0], AFCI_C1_FILTERS, AFCI_L1_LEN,
           afci_W2, afci_b2, AFCI_C2_FILTERS, AFCI_C2_KERNEL, AFCI_C2_STRIDE,
           AFCI_M2_MULT, AFCI_M2_SHIFT, 1,
           &s_r2[0][0], AFCI_L2_LEN);

    /* GlobalAvgPool -> requant 到 int8 */
    for (o = 0; o < AFCI_C2_FILTERS; o++)
    {
        int32_t sum = 0;
        for (t = 0; t < AFCI_L2_LEN; t++)
            sum += s_r2[o][t];
        int32_t gq = rdpot((int64_t)sum * (int64_t)AFCI_MG_MULT, AFCI_MG_SHIFT);
        s_g[o] = clamp8(gq, -127);
    }

    /* Dense -> logits int32 (Wd 形状 F x O) */
    int32_t best = -2147483647 - 1;
    int best_i = 0;
    for (cls = 0; cls < AFCI_NUM_CLASSES; cls++)
    {
        int32_t acc = afci_bd[cls];
        for (f = 0; f < AFCI_C2_FILTERS; f++)
            acc += (int32_t)afci_Wd[f * AFCI_NUM_CLASSES + cls] * (int32_t)s_g[f];
        if (logits) logits[cls] = acc;
        if (acc > best) { best = acc; best_i = cls; }
    }
    return best_i;
}
