/* 自动生成：由 train/config.py 同步，请勿手改。*/
#ifndef AFCI_CNN_CONFIG_H
#define AFCI_CNN_CONFIG_H

#define AFCI_INPUT_LEN   256
#define AFCI_NUM_CLASSES 2

#define AFCI_C1_FILTERS  8
#define AFCI_C1_KERNEL   9
#define AFCI_C1_STRIDE   2
#define AFCI_C2_FILTERS  16
#define AFCI_C2_KERNEL   7
#define AFCI_C2_STRIDE   2

#define AFCI_L1_LEN      124
#define AFCI_L2_LEN      59

/* 归一化: 0=meanstd */
#define AFCI_NORM_MEANSTD 1
#define AFCI_NORM_EPS    1.000000000e-06f

#endif
