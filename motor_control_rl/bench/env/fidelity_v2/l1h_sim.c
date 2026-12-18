/* Fidelity ladder v2: L1h / L2h harness (average inverter) around the SAME
 * controller header that the L3 switching harness uses
 * (vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_control.h,
 * included unmodified apart from the id-reference substitution that
 * env/fidelity/native.build also applies).
 *
 * Kept identical to L3 (vendor/pmsm_m1/tools/native_sim.c):
 *   - controller code, parameter array, state handling (float32 pmsm_control_step)
 *   - ISR at the middle of every 100 us PWM period; new compare counts become
 *     active at the next period (shadow latch), i.e. the same computation delay
 *   - compare-count quantisation (duty = counts/5000), angle advance (in the controller)
 *   - plant equations (double, RK4), load sampled at period start,
 *     speed reference sampled at the ISR instant, logging at period end
 * Removed (L1h): PWM switching / ripple (poles = duty*Vdc averaged over the
 *   period), dead time, current/bus ADC and encoder quantisation.
 * L2h (flag bit0): + average dead-time voltage, per phase and per half period:
 *   first half (falling edge of the high side): +Vdc*td if i<0 at the half start
 *   second half (rising edge):                  -Vdc*td if i>0 at the half start
 *   spread over the half period (same diode rule as native_sim.c).
 * Ablation flags: bit1 current ADC quantisation, bit2 encoder quantisation,
 *   bit3 bus ADC quantisation (same formulas as native_sim.c).
 */
#include <math.h>
#include <string.h>
#include "pmsm_control.h"
#define PI 3.14159265358979323846
#define NCOL 30

typedef struct { double rs, ld, lq, psi, j, b; } Plant;

static void phase_currents(const double *x, double *abc) {
    double angle = 4 * x[3] + PI / 2, co = cos(angle), si = sin(angle);
    double a = co * x[0] - si * x[1], b = si * x[0] + co * x[1];
    abc[0] = a; abc[1] = -.5 * a + sqrt(3.) / 2 * b; abc[2] = -.5 * a - sqrt(3.) / 2 * b;
}
static double torque(const Plant *m, const double *x) { return 6 * (m->psi * x[1] + (m->ld - m->lq) * x[0] * x[1]); }
static void derivative(const Plant *m, const double *x, const double *poles, double load, double *dx) {
    double angle = 4 * x[3] + PI / 2, co = cos(angle), si = sin(angle);
    double a = (2 * poles[0] - poles[1] - poles[2]) / 3, b = (poles[1] - poles[2]) / sqrt(3.);
    double vd = co * a + si * b, vq = -si * a + co * b, we = 4 * x[2];
    dx[0] = (vd - m->rs * x[0] + we * m->lq * x[1]) / m->ld;
    dx[1] = (vq - m->rs * x[1] - we * (m->ld * x[0] + m->psi)) / m->lq;
    dx[2] = (torque(m, x) - load - m->b * x[2]) / m->j; dx[3] = x[2];
    dx[4] = 1.5 * (vd * x[0] + vq * x[1]); dx[5] = 1.5 * m->rs * (x[0] * x[0] + x[1] * x[1]);
    dx[6] = load * x[2]; dx[7] = m->b * x[2] * x[2]; dx[8] = torque(m, x);
}
static void integrate(const Plant *m, double *state, double h, const double *poles, double load) {
    double k1[9], k2[9], k3[9], k4[9], tmp[9];
    derivative(m, state, poles, load, k1);
    for (int j = 0; j < 9; j++) tmp[j] = state[j] + h * k1[j] / 2; derivative(m, tmp, poles, load, k2);
    for (int j = 0; j < 9; j++) tmp[j] = state[j] + h * k2[j] / 2; derivative(m, tmp, poles, load, k3);
    for (int j = 0; j < 9; j++) tmp[j] = state[j] + h * k3[j]; derivative(m, tmp, poles, load, k4);
    for (int j = 0; j < 9; j++) state[j] += h * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) / 6;
}
static double current_adc(double x) { return (fmin(4095., fmax(0., floor(x / 40. * 2048. + 2048. + .5))) - 2048.) * 40. / 2048.; }
static double bus_adc(double x) { return fmin(4095., fmax(0., floor(x / 600. * 4095. + .5))) * 600. / 4095.; }
static double wrap(double theta) { double t = fmod(theta, 2 * PI); if (t < 0) t += 2 * PI; return t; }
static double encoder(double theta) { return fmod(floor(wrap(theta) * 16384. / (2 * PI) + .5), 16384.) * (2 * PI) / 16384.; }

/* Controller probe: lets tests replay L3's adc-replay.csv through this build. */
void l1h_control_probe(const double *u, const double *p, const double *s, double *n, double *y) { pmsm_control_step(u, p, s, n, y); }

/* p[20]: controller parameter array (same construction as native.build).
 * plant[6]: Rs, Ld, Lq, psi, J, B.
 * sc[8]: vdc, target_rpm, ramp_s, load_nm, load_time_s, deadtime_s, theta0_mech_rad, period_s.
 * out: cycles x NCOL (column order of native_sim.c control.csv). summary[8]: energies, peaks.
 * Returns 0 on success, 2 on invalid arguments. */
int l1h_run(const double *p, const double *plant, const double *sc, int cycles, int substeps, int flags,
            double *out, double *summary) {
    Plant m = {plant[0], plant[1], plant[2], plant[3], plant[4], plant[5]};
    double bus = sc[0], target_rpm = sc[1], ramp_time = sc[2], load_torque = sc[3], load_time = sc[4];
    double deadtime = sc[5], period = sc[7];
    if (cycles < 1 || substeps < 1 || substeps > 64 || !(period > 0) || !(ramp_time > 0)) return 2;
    double state[9] = {0};
    state[3] = sc[6];
    double s[PMSM_STATE_SIZE] = {0}, next[PMSM_STATE_SIZE], y[20] = {.5, .5, .5, 2500, 2500, 2500};
    double shadow[3] = {2500, 2500, 2500};
    double maximum_current = 0, maximum_phase = 0;
    int use_dead = flags & 1;
    double tbprd = p[15];
    for (int cycle = 0; cycle < cycles; cycle++) {
        double torque_before = state[8];
        double base = cycle * period, active[3];
        memcpy(active, shadow, sizeof(active));
        double load = base >= load_time - 1e-12 ? load_torque : 0.;   /* load_at(base) */
        for (int half = 0; half < 2; half++) {
            double poles[3], abc[3];
            phase_currents(state, abc);
            for (int j = 0; j < 3; j++) {
                double duty = active[j] / tbprd;
                poles[j] = duty * bus;
                if (use_dead && duty > 0. && duty < 1.) {
                    double dv = bus * deadtime / (period / 2);
                    if (half == 0 && abc[j] < 0) poles[j] += dv;
                    if (half == 1 && !(abc[j] < 0)) poles[j] -= dv;
                }
            }
            if (half == 1) {
                /* ISR at base + period/2: sample, control step, shadow for next period. */
                double u[7] = {(flags & 2) ? current_adc(abc[0]) : abc[0],
                               (flags & 2) ? current_adc(abc[1]) : abc[1],
                               (flags & 2) ? current_adc(abc[2]) : abc[2],
                               (flags & 4) ? encoder(state[3]) : wrap(state[3]),
                               target_rpm * 2 * PI / 60 * fmin((base + period / 2) / ramp_time, 1.),
                               (flags & 8) ? bus_adc(bus) : bus, 1};
                pmsm_control_step(u, p, s, next, y); memcpy(s, next, sizeof(s));
                for (int j = 0; j < 3; j++) shadow[j] = y[j + 3];
            }
            double h = period / 2 / substeps;
            for (int k = 0; k < substeps; k++) {
                maximum_current = fmax(maximum_current, hypot(state[0], state[1]));
                phase_currents(state, abc);
                for (int j = 0; j < 3; j++) maximum_phase = fmax(maximum_phase, fabs(abc[j]));
                integrate(&m, state, h, poles, load);
            }
        }
        double abc[3]; phase_currents(state, abc);
        double *r = out + (long)cycle * NCOL;
        r[0] = base + period; r[1] = target_rpm * fmin((base + period) / ramp_time, 1.);
        r[2] = state[2] * 60 / (2 * PI); r[3] = state[0]; r[4] = state[1]; r[5] = torque(&m, state);
        r[6] = base + period >= load_time - 1e-12 ? load_torque : 0.;
        for (int j = 0; j < 3; j++) r[7 + j] = abc[j];
        for (int j = 0; j < 3; j++) r[10 + j] = active[j] / tbprd;
        for (int j = 0; j < 3; j++) r[13 + j] = active[j];
        r[16] = y[8]; r[17] = y[9] * 60 / (2 * PI); r[18] = y[10]; r[19] = y[11]; r[20] = y[12]; r[21] = y[13];
        r[22] = y[14]; r[23] = y[15]; r[24] = y[16]; r[25] = s[0]; r[26] = s[1]; r[27] = s[2]; r[28] = state[3];
        r[29] = (state[8] - torque_before) / period;
    }
    double stored = .75 * (m.ld * state[0] * state[0] + m.lq * state[1] * state[1]) + .5 * m.j * state[2] * state[2];
    summary[0] = state[4]; summary[1] = state[5]; summary[2] = state[6]; summary[3] = state[7]; summary[4] = stored;
    summary[5] = state[4] - state[5] - state[6] - state[7] - stored; summary[6] = maximum_current; summary[7] = maximum_phase;
    return 0;
}
