#ifndef PMSM_CONTROL_H
#define PMSM_CONTROL_H
/* Portable single-precision controller, written for this simulation.
 * Common-mode continuous SVM follows the method documented by TI SVGEN_runCom.
 * Input/state are explicit: safe for ISR calls, SIL replay and Modelica external C.
 * No hardware registers, dynamic allocation or hidden mutable state.
 */
#include <math.h>
#include <stdint.h>
#include <float.h>

#define PMSM_PI_F 3.14159265358979323846f
#define PMSM_STATE_SIZE 8
static inline float pmsm_clip(float v,float lo,float hi) {return fminf(hi,fmaxf(lo,v));}

static inline int pmsm_valid_sample(const double *u) {
    for(int j=0;j<7;j++)if(!isfinite(u[j]) || fabs(u[j])>FLT_MAX)return 0;
    return u[6]>=.5 && u[5]>=10.;
}

static inline int pmsm_valid_parameters(const double *p) {
    for(int j=0;j<20;j++)if(!isfinite(p[j]) || fabs(p[j])>FLT_MAX)return 0;
    for(int j=6;j<=12;j++)if(p[j]<0.)return 0;
    return p[0]>0. && p[1]>0. && p[2]>0. && p[3]>=0. && p[4]>0. &&
        p[5]>0. && p[13]>0. && p[14]>0. && p[14]<=1. &&
        p[15]>=1. && p[15]<=65535. && floor(p[15])==p[15] &&
        p[16]>=1. && p[16]<=65535. && floor(p[16])==p[16] &&
        p[17]>0. && p[17]<=1. && p[18]>=0.;
}

static inline int pmsm_valid_state(const double *state,const double *p) {
    for(int j=0;j<PMSM_STATE_SIZE;j++)
        if(!isfinite(state[j]) || fabs(state[j])>FLT_MAX)return 0;
    return state[4]>=0. && state[4]<p[16] && floor(state[4])==state[4] &&
        (state[7]==0. || state[7]==1.);
}

/* input: alpha V, beta V, DC bus V, timer period counts, PWM period seconds.
 * output: duties A/B/C, compare counts A/B/C, sector, T1/T2/T0 seconds.
 * High output when up/down counter is below the compare value.
 */
static inline void pmsm_svpwm(const double *u,double *y) {
    int valid=1;
    for(int j=0;j<5;j++)if(!isfinite(u[j]) || fabs(u[j])>FLT_MAX)valid=0;
    if(!valid || u[2]<=0. || u[3]<1. || u[3]>65535. || u[4]<=0.) {
        for(int j=0;j<10;j++)y[j]=0.;
        for(int j=0;j<3;j++){y[j]=.5;y[j+3]=isfinite(u[3]) && u[3]>=1. && u[3]<=65535.?floor(u[3]/2.+.5):0.;}
        y[6]=1.;y[9]=isfinite(u[4]) && u[4]>0.?u[4]:0.;
        return;
    }
    float a=(float)u[0],b=(float)u[1],vdc=(float)u[2],ts=(float)u[4];
    /* This reference supports linear SVM only, including standalone calls. */
    double magnitude=hypot((double)a,(double)b),limit=(double)vdc/sqrt(3.);
    if(magnitude>limit){a=(float)(a*limit/magnitude);b=(float)(b*limit/magnitude);}
    float phase[3]={a,-.5f*a+.8660254037844386f*b,-.5f*a-.8660254037844386f*b};
    float hi=fmaxf(phase[0],fmaxf(phase[1],phase[2]));
    float lo=fminf(phase[0],fminf(phase[1],phase[2]));
    float common=.5f*(hi+lo);
    for(int j=0;j<3;j++) {
        float d=pmsm_clip(.5f+(phase[j]-common)/vdc,0.f,1.f);
        y[j]=d; y[j+3]=(double)lroundf(d*(float)u[3]);
    }
    float angle=atan2f(b,a); if(angle<0.f) angle+=2.f*PMSM_PI_F;
    int sector=(int)floorf(angle/(PMSM_PI_F/3.f))+1; if(sector>6) sector=6;
    float local=angle-(sector-1)*(PMSM_PI_F/3.f);
    float scale=ts*1.7320508075688772f*hypotf(a,b)/vdc;
    y[6]=sector; y[7]=scale*sinf(PMSM_PI_F/3.f-local); y[8]=scale*sinf(local);
    y[9]=fmaxf(0.f,ts-(float)y[7]-(float)y[8]);
}

/* u[7]: calibrated ia,ib,ic [A], encoder mechanical angle [rad,0..2pi),
 * speed reference [rad/s], measured Vdc [V], enable [0/1].
 * p[20]: Rs,Ld,Lq,psi,polePairs,Ts,Kpd,Kpq,KiI,KawI,KpW,KiW,KawW,
 * IrefMax,linearModulationMax,TBPRD,speedDivider,speedFilterAlpha,
 * voltageAngleAdvanceInPeriods,reserved.
 * state[8]: id integral,iq integral,speed integral,iq ref,divider phase,
 * speed estimate,last encoder angle at speed update,initialized flag.
 * y[20]: duty ABC,CMP ABC,id,iq,iqRef,speedEstimate,vd,vq,saturation,
 * sector,T1,T2,T0,Vdc,voltageAlpha,voltageBeta.
 */
static inline void pmsm_control_step(const double *u,const double *p,const double *old,double *next,double *y) {
    float s[PMSM_STATE_SIZE];
    for(int j=0;j<20;j++)y[j]=0.;
    if(!pmsm_valid_sample(u) || !pmsm_valid_parameters(p) || !pmsm_valid_state(old,p)) {
        for(int j=0;j<PMSM_STATE_SIZE;j++)next[j]=0.;
        for(int j=0;j<3;j++){y[j]=.5;y[j+3]=isfinite(p[15]) && p[15]>=1. && p[15]<=65535.?floor(p[15]/2.+.5):0.;}
        return;
    }
    for(int j=0;j<PMSM_STATE_SIZE;j++)s[j]=(float)old[j];
    float ts=(float)p[5],theta=(float)u[3],pp=(float)p[4],bus=(float)u[5];
    float alpha=(2.f*(float)u[0]-(float)u[1]-(float)u[2])/3.f;
    float beta=((float)u[1]-(float)u[2])*.5773502691896258f;
    float electrical=pp*theta+PMSM_PI_F/2.f;
    float co=cosf(electrical),si=sinf(electrical);
    float id=co*alpha+si*beta,iq=-si*alpha+co*beta;
    int divider=(int)p[16]; if(divider<1)divider=1;
    /* Absolute encoder angle is not a displacement since the previous ISR. */
    if(s[7]<.5f){s[6]=theta;s[5]=0.f;s[4]=0.f;s[7]=1.f;}
    if((int)s[4]==0) {
        float delta=theta-s[6];
        if(delta>PMSM_PI_F)delta-=2.f*PMSM_PI_F;
        if(delta< -PMSM_PI_F)delta+=2.f*PMSM_PI_F;
        float speed=delta/(ts*divider);
        s[5]+=(float)p[17]*(speed-s[5]); s[6]=theta;
        float error=(float)u[4]-s[5];
        float demand=(float)p[10]*error+s[2];
        s[3]=pmsm_clip(demand,-(float)p[13],(float)p[13]);
        s[2]+=ts*divider*((float)p[11]*error+(float)p[12]*(s[3]-demand));
    }
    s[4]=(float)(((int)s[4]+1)%divider);
    float we=pp*s[5],ed=-id,eq=s[3]-iq;
    float rawd=(float)p[6]*ed+s[0]-we*(float)p[2]*iq;
    float rawq=(float)p[7]*eq+s[1]+we*((float)p[1]*id+(float)p[3]);
    float norm=hypotf(rawd,rawq),cap=bus*.5773502691896258f*(float)p[14];
    float scale=norm>cap?cap/norm:1.f,vd=rawd*scale,vq=rawq*scale;
    s[0]+=ts*((float)p[8]*ed+(float)p[9]*(vd-rawd));
    s[1]+=ts*((float)p[8]*eq+(float)p[9]*(vq-rawq));
    float advance=electrical+we*ts*(float)p[18];
    co=cosf(advance);si=sinf(advance);
    double inputs[5]={co*vd-si*vq,si*vd+co*vq,bus,p[15],ts},sv[10];
    pmsm_svpwm(inputs,sv);
    for(int j=0;j<6;j++)y[j]=sv[j];
    y[6]=id;y[7]=iq;y[8]=s[3];y[9]=s[5];y[10]=vd;y[11]=vq;y[12]=norm>cap;
    y[13]=sv[6];y[14]=sv[7];y[15]=sv[8];y[16]=sv[9];y[17]=bus;y[18]=inputs[0];y[19]=inputs[1];
    for(int j=0;j<PMSM_STATE_SIZE;j++)next[j]=s[j];
}

/* Analytic center-aligned, active-high complementary gates with delayed turn-on.
 * Steady periodic gate state; raw PWM is high at the counter-zero boundary.
 */
static inline void pmsm_bridge_gates(double t,double duty,double ts,double dead,double *gate) {
    if(duty<=0.){gate[0]=0.;gate[1]=1.;return;}
    if(duty>=1.){gate[0]=1.;gate[1]=0.;return;}
    double fall=.5*ts*duty,rise=ts-fall;
    double since_rise=t<fall?t+ts-rise:t-rise;
    gate[0]=((t<fall || t>=rise) && since_rise>=dead)?1.:0.;
    gate[1]=(t>=fall+dead && t<rise)?1.:0.;
}
#endif
