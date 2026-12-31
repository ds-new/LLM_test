#ifndef PMSM_ISR_ADAPTER_H
#define PMSM_ISR_ADAPTER_H
#include "pmsm_control.h"
#include <string.h>

/* Hardware boundary to implement for a selected board. Call adc_complete()
 * once per PWM period after the timer-period ADC trigger. Configure the PWM
 * peripheral to latch all three shadow compares at counter zero, generate
 * complementary outputs, insert 1 us dead time, and force all gates OFF
 * on a hardware trip. The peripheral setup is not implemented by this file.
 */
typedef struct {
    double parameters[20];
    double controller_state[PMSM_STATE_SIZE];
    void (*write_shadow_compares)(uint16_t a,uint16_t b,uint16_t c);
    void (*force_all_gates_off)(void);
} PmsmIsrAdapter;

static inline void pmsm_adc_complete(PmsmIsrAdapter *drive,const double calibrated_sample[7]) {
    double next[PMSM_STATE_SIZE],output[20];
    if(!pmsm_valid_sample(calibrated_sample) || !pmsm_valid_parameters(drive->parameters) ||
       !pmsm_valid_state(drive->controller_state,drive->parameters)) {
        drive->force_all_gates_off();
        memset(drive->controller_state,0,sizeof(drive->controller_state));
        return;
    }
    pmsm_control_step(calibrated_sample,drive->parameters,drive->controller_state,next,output);
    memcpy(drive->controller_state,next,sizeof(next));
    drive->write_shadow_compares((uint16_t)output[3],(uint16_t)output[4],(uint16_t)output[5]);
}
#endif
