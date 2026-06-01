/*
 * AFCI 实时电弧检测 —— TMS320F28P55x 主程序模板
 * ----------------------------------------------------------------------------
 * 数据流：ePWM 定时触发 ADC -> ADC 中断逐点采样 -> ping-pong 满窗 ->
 *         主循环 afci_preproc + afci_cnn_infer -> 投票去抖 -> GPIO 输出电弧告警
 *
 * 依赖：C2000Ware 的 driverlib（在 CCS 工程里 #include "driverlib.h" / "device.h"）。
 *       本文件是集成模板：标 ★TODO 的地方按你的硬件（ADC 通道、采样率、告警 GPIO）改。
 *       推理相关的 afci_*.c 已在主机上逐位验证，无需改动。
 *
 * 提示：F28P55x 内置 NPU，可把 afci_cnn_infer 换成 NPU 加速版本，见 README「NPU 加速」。
 */

#include "driverlib.h"
#include "device.h"

#include "afci_runtime.h"
#include "afci_cnn.h"

/* ★TODO: 按实际接线 */
#define ARC_ALARM_GPIO   12          /* 告警输出引脚 */
#define ADC_RESULT_BASE  ADCARESULT_BASE
#define ADC_BASE         ADCA_BASE
#define ADC_SOC          ADC_SOC_NUMBER0
#define ADC_INT          ADC_INT_NUMBER1

__interrupt void adcA1ISR(void);

int main(void)
{
    Device_init();
    Device_initGPIO();
    Interrupt_initModule();
    Interrupt_initVectorTable();

    /* 告警 GPIO */
    GPIO_setPinConfig(GPIO_12_GPIO12);   /* ★TODO: 与 ARC_ALARM_GPIO 对应 */
    GPIO_setDirectionMode(ARC_ALARM_GPIO, GPIO_DIR_MODE_OUT);
    GPIO_writePin(ARC_ALARM_GPIO, 0);

    /* ADC 初始化（12 位，单端）；★TODO: 设置实际通道与时钟分频 */
    ADC_setPrescaler(ADC_BASE, ADC_CLK_DIV_2_0);
    ADC_setMode(ADC_BASE, ADC_RESOLUTION_12BIT, ADC_MODE_SINGLE_ENDED);
    ADC_enableConverter(ADC_BASE);
    DEVICE_DELAY_US(1000);

    /* ePWM 触发的 SOC：采样率 = ePWM 周期。★TODO: 配置 ePWM 周期 = 1/Fs */
    ADC_setupSOC(ADC_BASE, ADC_SOC, ADC_TRIGGER_EPWM1_SOCA,
                 ADC_CH_ADCIN0, 15);
    ADC_setInterruptSource(ADC_BASE, ADC_INT, ADC_SOC);
    ADC_enableInterrupt(ADC_BASE, ADC_INT);
    ADC_clearInterruptStatus(ADC_BASE, ADC_INT);

    Interrupt_register(INT_ADCA1, &adcA1ISR);
    Interrupt_enable(INT_ADCA1);

    afci_rt_init();

    /* ★TODO: 启动 ePWM1，使其以采样率 Fs 产生 SOCA 触发 */

    EINT;
    ERTM;

    for (;;)
    {
        int cls, confirmed;
        if (afci_rt_poll(&cls, &confirmed))
        {
            /* 每完成一个窗的推理就来一次（实时） */
            GPIO_writePin(ARC_ALARM_GPIO, confirmed ? 1 : 0);
            /* 如需脱扣/上报，在此处理 confirmed==1 的动作 */
        }
        /* 主循环其余低优先级任务可放这里 */
    }
}

/* ADC 转换完成中断：取一个采样喂给运行时（极轻量）。 */
__interrupt void adcA1ISR(void)
{
    int16_t s = (int16_t)ADC_readResult(ADC_RESULT_BASE, ADC_SOC);
    afci_rt_on_sample(s);

    ADC_clearInterruptStatus(ADC_BASE, ADC_INT);
    Interrupt_clearACKGroup(INTERRUPT_ACK_GROUP1);
}
