/* 主机端整链路测试：int16 原始窗 -> afci_preproc -> afci_cnn_infer -> 类别。
 * 验证设备端预处理(去均值/标准化/量化)对任意增益偏置都能正确分类。
 * 编译: gcc -O2 -o pc_pipeline_test pc_pipeline_test.c afci_cnn.c afci_preproc.c -lm
 */
#include <stdio.h>
#include "afci_cnn.h"
#include "afci_preproc.h"
#include "afci_cnn_rawvec.h"

int main(void)
{
    int n, ncorrect = 0;
    int8_t win[AFCI_INPUT_LEN];
    for (n = 0; n < AFCI_RAW_COUNT; n++)
    {
        const int16_t *raw = afci_raw_input + (long)n * AFCI_INPUT_LEN;
        afci_preproc(raw, win);
        int cls = afci_cnn_infer(win, 0);
        int ok = (cls == afci_raw_expected_class[n]);
        ncorrect += ok;
        printf("raw %d: class=%d (exp %d)  %s\n",
               n, cls, afci_raw_expected_class[n], ok ? "ok" : "WRONG");
    }
    printf("\n整链路 %d/%d 正确。%s\n", ncorrect, AFCI_RAW_COUNT,
           ncorrect == AFCI_RAW_COUNT ? "[PASS]" : "[FAIL]");
    return ncorrect == AFCI_RAW_COUNT ? 0 : 1;
}
