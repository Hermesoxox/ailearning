#include "afci_preproc.h"
#include "afci_cnn_weights.h"   /* AFCI_SX0 */
#include <math.h>

void afci_preproc(const int16_t *raw, int8_t *out)
{
    int i;
    float mean = 0.0f, var = 0.0f, inv;

    /* 均值 */
    for (i = 0; i < AFCI_INPUT_LEN; i++)
        mean += (float)raw[i];
    mean /= (float)AFCI_INPUT_LEN;

    /* 方差 -> 标准差 */
    for (i = 0; i < AFCI_INPUT_LEN; i++)
    {
        float d = (float)raw[i] - mean;
        var += d * d;
    }
    var /= (float)AFCI_INPUT_LEN;

    /* w = (x-mean)/(std+eps);  xq = round(w / SX0)，clamp 到 int8 */
    inv = 1.0f / (sqrtf(var) + AFCI_NORM_EPS);
    {
        float q = inv / AFCI_SX0;
        for (i = 0; i < AFCI_INPUT_LEN; i++)
        {
            float w = ((float)raw[i] - mean) * q;
            int32_t v = (int32_t)lroundf(w);
            if (v > 127)  v = 127;
            if (v < -127) v = -127;
            out[i] = (int8_t)v;
        }
    }
}
