/* 主机端逐位验证：用 train.py 导出的测试向量跑引擎，对比期望 logits。
 * 编译: gcc -O2 -o pc_test pc_test.c afci_cnn.c
 */
#include <stdio.h>
#include "afci_cnn.h"
#include "afci_cnn_testvec.h"

int main(void)
{
    int n, i, ok = 1, ncorrect = 0;
    for (n = 0; n < AFCI_TEST_COUNT; n++)
    {
        int32_t logits[AFCI_NUM_CLASSES];
        const int8_t *in = afci_test_input + (long)n * AFCI_INPUT_LEN;
        int cls = afci_cnn_infer(in, logits);
        int vec_ok = (cls == afci_test_expected_class[n]);
        for (i = 0; i < AFCI_NUM_CLASSES; i++)
            if (logits[i] != afci_test_expected_logits[n * AFCI_NUM_CLASSES + i])
                vec_ok = 0;
        if (cls == afci_test_expected_class[n]) ncorrect++;
        if (!vec_ok) ok = 0;
        printf("vec %d: class=%d (exp %d) logits=[%ld, %ld]  %s\n",
               n, cls, afci_test_expected_class[n],
               (long)logits[0], (long)logits[1], vec_ok ? "ok" : "MISMATCH");
    }
    printf("\n%d/%d 类别正确; ", ncorrect, AFCI_TEST_COUNT);
    printf(ok ? "[PASS] C 引擎与 Python 逐位一致。\n"
              : "[FAIL] 存在逐位不一致！\n");
    return ok ? 0 : 1;
}
