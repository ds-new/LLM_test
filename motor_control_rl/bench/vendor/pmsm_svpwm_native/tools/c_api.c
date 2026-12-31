#include "../PMSMDrive/Resources/Include/pmsm_control.h"
#include "../PMSMDrive/Resources/Include/pmsm_isr_adapter.h"
void svpwm_probe(const double *u,double *y){pmsm_svpwm(u,y);}
void control_probe(const double *u,const double *p,const double *s,double *n,double *y){pmsm_control_step(u,p,s,n,y);}
void bridge_probe(double t,double duty,double ts,double dead,double *y){pmsm_bridge_gates(t,duty,ts,dead,y);}
static int adapter_trip_count,adapter_write_count;
static void adapter_trip(void){adapter_trip_count++;}
static void adapter_write(uint16_t a,uint16_t b,uint16_t c){(void)a;(void)b;(void)c;adapter_write_count++;}
void adapter_state_probe(const double *u,const double *p,const double *state,double *counts) {
    PmsmIsrAdapter adapter={0};
    memcpy(adapter.parameters,p,sizeof(adapter.parameters));
    memcpy(adapter.controller_state,state,sizeof(adapter.controller_state));
    adapter.force_all_gates_off=adapter_trip;adapter.write_shadow_compares=adapter_write;
    adapter_trip_count=0;adapter_write_count=0;
    pmsm_adc_complete(&adapter,u);
    counts[0]=adapter_trip_count;counts[1]=adapter_write_count;
}
void adapter_probe(const double *u,const double *p,double *counts) {
    double state[PMSM_STATE_SIZE]={0};adapter_state_probe(u,p,state,counts);
}
