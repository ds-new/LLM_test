/* Event-resolved six-switch inverter + PMSM SIL harness.
 * The plant is double precision; the controller is the shared float32 header.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pmsm_control.h"
#include "generated_parameters.h"
#define PI 3.14159265358979323846

static double state[9]={0},bus=400.,period=1e-4,deadtime=1e-6,latency=5e-6;
static double max_step=2e-6,target_rpm=3000.;
static const double load_torque=RUN_LOAD,load_time=RUN_LOAD_TIME,ramp_time=RUN_RAMP;
static double load_at(double t){return t>=load_time-1e-12?load_torque:0.;}
static void phase_currents(const double *x,double *abc) {
    double angle=4*x[3]+PI/2,co=cos(angle),si=sin(angle);
    double a=co*x[0]-si*x[1],b=si*x[0]+co*x[1];
    abc[0]=a;abc[1]=-.5*a+sqrt(3.)/2*b;abc[2]=-.5*a-sqrt(3.)/2*b;
}
static double torque(const double *x){return 6*(MACHINE_PSI*x[1]+(MACHINE_LD-MACHINE_LQ)*x[0]*x[1]);}
static void derivative(const double *x,const double *poles,double load,double *dx) {
    double angle=4*x[3]+PI/2,co=cos(angle),si=sin(angle);
    double a=(2*poles[0]-poles[1]-poles[2])/3,b=(poles[1]-poles[2])/sqrt(3.);
    double vd=co*a+si*b,vq=-si*a+co*b,we=4*x[2];
    dx[0]=(vd-MACHINE_RS*x[0]+we*MACHINE_LQ*x[1])/MACHINE_LD;
    dx[1]=(vq-MACHINE_RS*x[1]-we*(MACHINE_LD*x[0]+MACHINE_PSI))/MACHINE_LQ;
    dx[2]=(torque(x)-load-MACHINE_B*x[2])/MACHINE_J;dx[3]=x[2];
    dx[4]=1.5*(vd*x[0]+vq*x[1]);dx[5]=1.5*MACHINE_RS*(x[0]*x[0]+x[1]*x[1]);
    dx[6]=load*x[2];dx[7]=MACHINE_B*x[2]*x[2];dx[8]=torque(x);
}
static void integrate(double h,const double *poles,double load) {
    double k1[9],k2[9],k3[9],k4[9],tmp[9];
    derivative(state,poles,load,k1);
    for(int j=0;j<9;j++)tmp[j]=state[j]+h*k1[j]/2;derivative(tmp,poles,load,k2);
    for(int j=0;j<9;j++)tmp[j]=state[j]+h*k2[j]/2;derivative(tmp,poles,load,k3);
    for(int j=0;j<9;j++)tmp[j]=state[j]+h*k3[j];derivative(tmp,poles,load,k4);
    for(int j=0;j<9;j++)state[j]+=h*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6;
}
static double current_adc(double x){return (fmin(4095.,fmax(0.,floor(x/40.*2048.+2048.+.5)))-2048.)*40./2048.;}
static double bus_adc(double x){return fmin(4095.,fmax(0.,floor(x/600.*4095.+.5)))*600./4095.;}
static double encoder(double theta){double t=fmod(theta,2*PI);if(t<0)t+=2*PI;return fmod(floor(t*16384./(2*PI)+.5),16384.)*(2*PI)/16384.;}
static int compare_double(const void *a,const void *b){double d=*(const double*)a-*(const double*)b;return d<0?-1:d>0;}

int main(int argc,char **argv) {
    if(argc<2){fprintf(stderr,"Usage: native_sim output-directory [maximum-step-us] [deadtime-us] [target-rpm] [bus-v] [initial-angle-rad]\n");return 2;}
    if(argc>2)max_step=atof(argv[2])*1e-6;
    if(argc>3)deadtime=atof(argv[3])*1e-6;
    if(argc>4)target_rpm=atof(argv[4]);
    if(argc>5)bus=atof(argv[5]);
    if(argc>6)state[3]=atof(argv[6]);
    if(!isfinite(max_step) || !isfinite(deadtime) || !isfinite(bus) || !isfinite(target_rpm) || !isfinite(state[3]) ||
       max_step<=0 || max_step>5e-6 || deadtime<0 || bus<10 || bus>600 || fabs(target_rpm)>10000)return 2;
    /* Event scheduler is confined to one period. Enforce the ADC quiet window
       and enough half-pulse width for turn-on before the next period boundary. */
    if((1.-CONTROL_PARAMETERS[14])*period/4.<deadtime+.5e-6-1e-12) {
        fprintf(stderr,"Modulation/deadtime leaves less than 0.5 us ADC settling margin.\n");return 2;
    }
    char path[2048];
    snprintf(path,sizeof(path),"%s/control.csv",argv[1]);FILE *control=fopen(path,"w");
    snprintf(path,sizeof(path),"%s/switching.csv",argv[1]);FILE *trace=fopen(path,"w");
    snprintf(path,sizeof(path),"%s/adc-replay.csv",argv[1]);FILE *replay=fopen(path,"w");
    if(!control || !trace || !replay)return 3;
    fprintf(control,"time_s,speed_reference_rpm,speed_rpm,id_a,iq_a,torque_nm,load_nm,ia_a,ib_a,ic_a,duty_a,duty_b,duty_c,cmp_a,cmp_b,cmp_c,iq_ref_a,speed_estimate_rpm,vd_v,vq_v,saturated,sector,t1_s,t2_s,t0_s,id_integrator,iq_integrator,speed_integrator,angle_rad,torque_cycle_mean_nm\n");
    fprintf(trace,"time_s,carrier_count,cmp_a,cmp_b,cmp_c,AH,AL,BH,BL,CH,CL,va_v,vb_v,vc_v,vab_v,ia_a,ib_a,ic_a,id_a,iq_a,torque_nm,adc_trigger,shadow_load\n");
    fprintf(replay,"time_s,ia_adc,ib_adc,ic_adc,encoder_rad,ref_rad_s,bus_adc,enable");
    for(int j=0;j<PMSM_STATE_SIZE;j++)fprintf(replay,",s%d",j);for(int j=0;j<20;j++)fprintf(replay,",y%d",j);fprintf(replay,"\n");
    double s[PMSM_STATE_SIZE]={0},next[PMSM_STATE_SIZE],y[20]={.5,.5,.5,2500,2500,2500},pending[3]={2500,2500,2500},shadow[3]={2500,2500,2500};
    double maximum_current=0,maximum_phase=0;long integration_steps=0,gate_checks=0;
    for(int cycle=0;cycle<RUN_CYCLES;cycle++) {
        double torque_before=state[8];
        double base=cycle*period,active[3];memcpy(active,shadow,sizeof(active));
        double events[20]={0,period/2,period/2+latency,period};int count=4;
        for(int j=0;j<3;j++) {
            double fall=active[j]/1e8,rise=period-fall;
            events[count++]=fall;events[count++]=fall+deadtime;events[count++]=rise;events[count++]=rise+deadtime;
        }
        qsort(events,count,sizeof(double),compare_double);
        double unique[20];int size=0;
        for(int j=0;j<count;j++)if(size==0 || events[j]-unique[size-1]>1e-12)unique[size++]=events[j];
        int diode_high[3]={0};
        for(int e=0;e<size-1;e++) {
            double t=unique[e],end=unique[e+1],abc[3];phase_currents(state,abc);
            for(int j=0;j<3;j++) {
                double fall=active[j]/1e8,rise=period-fall;
                if(fabs(t-fall)<1e-12 || fabs(t-rise)<1e-12)diode_high[j]=abc[j]<0;
            }
            if(fabs(t-period/2)<1e-12) {
                double u[7]={current_adc(abc[0]),current_adc(abc[1]),current_adc(abc[2]),encoder(state[3]),
                             target_rpm*2*PI/60*fmin((base+t)/ramp_time,1.),bus_adc(bus),1};
                fprintf(replay,"%.12g",base+t);for(int j=0;j<7;j++)fprintf(replay,",%.17g",u[j]);
                for(int j=0;j<PMSM_STATE_SIZE;j++)fprintf(replay,",%.17g",s[j]);
                pmsm_control_step(u,CONTROL_PARAMETERS,s,next,y);memcpy(s,next,sizeof(s));
                for(int j=0;j<20;j++)fprintf(replay,",%.17g",y[j]);fprintf(replay,"\n");
                for(int j=0;j<3;j++)pending[j]=y[j+3];
            }
            if(fabs(t-period/2-latency)<1e-12)memcpy(shadow,pending,sizeof(shadow));
            double gates[6],poles[3];
            for(int j=0;j<3;j++) {
                pmsm_bridge_gates((t+end)/2,active[j]/5000.,period,deadtime,&gates[2*j]);
                if(gates[2*j]*gates[2*j+1]!=0)return 4;
                poles[j]=gates[2*j]?bus:gates[2*j+1]?0:diode_high[j]?bus:0;
                gate_checks++;
            }
            int n=(int)ceil((end-t)/max_step-1e-10);if(n<1)n=1;double h=(end-t)/n;
            for(int k=0;k<n;k++) {
                double now=base+t+k*h;phase_currents(state,abc);
                maximum_current=fmax(maximum_current,hypot(state[0],state[1]));
                for(int j=0;j<3;j++)maximum_phase=fmax(maximum_phase,fabs(abc[j]));
                if((now>=.079 && now<=.081) || (now>=.599 && now<=.602) || (now>=1.18 && now<=1.182)) {
                    double local=t+k*h,cnt=local<period/2?local*1e8:(period-local)*1e8;
                    double neutral=(poles[0]+poles[1]+poles[2])/3;
                    fprintf(trace,"%.12g,%.9g",now,cnt);
                    for(int j=0;j<3;j++)fprintf(trace,",%.9g",active[j]);
                    for(int j=0;j<6;j++)fprintf(trace,",%.0f",gates[j]);
                    for(int j=0;j<3;j++)fprintf(trace,",%.9g",poles[j]-neutral);
                    fprintf(trace,",%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d\n",poles[0]-poles[1],abc[0],abc[1],abc[2],state[0],state[1],torque(state),fabs(local-period/2)<1e-12,fabs(local)<1e-12);
                }
                integrate(h,poles,load_at(base));integration_steps++;
            }
        }
        double abc[3];phase_currents(state,abc);
        fprintf(control,"%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g",base+period,target_rpm*fmin((base+period)/ramp_time,1.),state[2]*60/(2*PI),state[0],state[1],torque(state),load_at(base+period));
        for(int j=0;j<3;j++)fprintf(control,",%.9g",abc[j]);
        for(int j=0;j<3;j++)fprintf(control,",%.9g",active[j]/5000.);
        for(int j=0;j<3;j++)fprintf(control,",%.9g",active[j]);
        fprintf(control,",%.9g,%.9g,%.9g,%.9g,%.0f,%.0f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.12g,%.12g\n",y[8],y[9]*60/(2*PI),y[10],y[11],y[12],y[13],y[14],y[15],y[16],s[0],s[1],s[2],state[3],(state[8]-torque_before)/period);
    }
    fclose(control);fclose(trace);fclose(replay);
    double stored=.75*(MACHINE_LD*state[0]*state[0]+MACHINE_LQ*state[1]*state[1])+.5*MACHINE_J*state[2]*state[2];
    snprintf(path,sizeof(path),"%s/solver-metrics.json",argv[1]);FILE *metric=fopen(path,"w");
    fprintf(metric,"{\"integration_steps\":%ld,\"gate_checks\":%ld,\"shoot_through_count\":0,\"max_step_s\":%.12g,\"deadtime_s\":%.12g,\"peak_current_vector_a\":%.12g,\"peak_phase_current_a\":%.12g,\"input_energy_j\":%.12g,\"copper_loss_j\":%.12g,\"load_energy_j\":%.12g,\"friction_loss_j\":%.12g,\"stored_energy_j\":%.12g,\"energy_residual_j\":%.12g}\n",integration_steps,gate_checks,max_step,deadtime,maximum_current,maximum_phase,state[4],state[5],state[6],state[7],stored,state[4]-state[5]-state[6]-state[7]-stored);
    fclose(metric);return 0;
}
