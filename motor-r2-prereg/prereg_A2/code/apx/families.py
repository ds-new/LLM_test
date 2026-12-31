"""Sizing problems with one unknown x: find the smallest x that meets a requirement.

Every text names the secondary effect in words and gives the numbers it needs. The COMPLETE check (level hi) uses the family's relation. The SIMPLIFIED
check (level lo) is the same relation with that effect left out, which is how quick hand formulas usually differ from the fuller model. `need(x, p, full)`
is the requirement itself (True when x is large enough); x_min has a closed form or a numerical root, and the tests check one against the other.

groups: train (35, used in RL), near (8, other engineering problems, never trained on), far (8, everyday word problems, never trained on).
The parameter ranges are chosen so that every family is one of two clean kinds, for every task that can be drawn:
  conflict (32 training families, all near and far ones)   the effect changes x_min by more than 6%, so no answer can pass both checks
  control  (3 training families)                           the effect changes x_min by less than 1%, so each exact answer passes both checks"""
import math
from dataclasses import dataclass
from typing import Callable

PI, G = math.pi, 9.81
FAMILIES = {}


def r3(x, n=3):
    return float(f'{x:.{n}g}')


def fmt(x):
    s = f'{x:.10g}'
    return s if 'e' not in s else f'{x:.10f}'.rstrip('0').rstrip('.')


def root(ok, x0):
    """smallest x with ok(x), ok monotone False -> True; bracketed around x0"""
    lo, hi = x0, x0
    for _ in range(80):
        if not ok(lo): break
        lo /= 1.5
    for _ in range(80):
        if ok(hi): break
        hi *= 1.5
    assert not ok(lo) and ok(hi), 'no bracket'
    for _ in range(100):
        m = math.sqrt(lo * hi)
        lo, hi = (lo, m) if ok(m) else (m, hi)
    return hi


@dataclass(frozen=True)
class Family:
    name: str
    group: str                       # train | near | far
    domain: str
    effect: str                      # the secondary effect the simplified check leaves out
    unit: str
    ask: str                         # "the smallest ..."
    sample: Callable                 # rng -> p
    x: Callable                      # (p, full) -> x_min
    need: Callable                   # (x, p, full) -> bool
    text: Callable                   # p -> situation and requirement
    relation: str                    # the stated relation ('' for everyday problems)
    trace: Callable                  # p -> intermediate values that appear only when the effect was worked out
    control: bool = False            # the effect is too small to matter for either check

    def x_lo(self, p): return self.x(p, False)
    def x_hi(self, p): return self.x(p, True)
    def bias(self, p): return self.x_lo(p) / self.x_hi(p) - 1


def add(**k):
    f = Family(**k); assert f.name not in FAMILIES; FAMILIES[f.name] = f


def U(rng, a, b, n=3): return r3(float(rng.uniform(a, b)), n)
def LU(rng, a, b, n=3): return r3(float(math.exp(rng.uniform(math.log(a), math.log(b)))), n)
def I(rng, a, b): return int(rng.integers(a, b + 1))


# ------------------------------------------------------------------ train, controls: effects that hardly matter
def _p(p): return 1025 * G * p['h']
add(name='hull_compressibility', group='train', control=True, domain='marine', effect='compression of seawater', unit='mm', ask='wall thickness t',
    sample=lambda g: dict(r=U(g, .4, 1.5), h=I(g, 30, 86) * 50, s=I(g, 30, 90) * 10),
    x=lambda p, full: _p(p) * (1 + (_p(p) / (2 * 2.34e9) if full else 0)) * p['r'] / (p['s'] * 1e6) * 1e3,
    need=lambda x, p, full: _p(p) * (1 + (_p(p) / (2 * 2.34e9) if full else 0)) * p['r'] / (x / 1e3) <= p['s'] * 1e6,
    text=lambda p: f"A submersible has a thin-walled cylindrical pressure hull of radius {fmt(p['r'])} m. It works at a depth of {p['h']} m in seawater with a surface density of 1025 kg/m³ (g = 9.81 m/s²). Seawater is slightly compressible, with bulk modulus K = 2.34 GPa, and this raises the pressure at depth. The hoop stress in the wall must not exceed {p['s']} MPa.",
    relation='Pressure at depth: p = ρ g h (1 + ρ g h / (2K)). Hoop stress: p r / t.',
    trace=lambda p: [1 + _p(p) / (2 * 2.34e9), _p(p) * (1 + _p(p) / (2 * 2.34e9)) / 1e6])

add(name='cable_air_buoyancy', group='train', control=True, domain='lifting', effect='buoyancy of air', unit='mm²', ask='rope cross-section A',
    sample=lambda g: (lambda V, rho: dict(V=V, m=r3(V * rho), n=I(g, 4, 8), s=I(g, 8, 18) * 100))(U(g, .5, 6), float(g.uniform(140, 420))),
    x=lambda p, full: (p['m'] - (1.2 * p['V'] if full else 0)) * G * p['n'] / p['s'],
    need=lambda x, p, full: (p['m'] - (1.2 * p['V'] if full else 0)) * G * p['n'] / x <= p['s'],
    text=lambda p: f"A crane lifts a wrapped bale of foam insulation with mass {fmt(p['m'])} kg and volume {fmt(p['V'])} m³ in still air of density 1.20 kg/m³ (g = 9.81 m/s²). The surrounding air carries a small part of the weight. The rope is sized with a safety factor of {p['n']} on the net load, and the resulting stress must not exceed {p['s']} MPa.",
    relation='Net load = (m − ρ_air V) g. Stress = safety factor × net load / A.',
    trace=lambda p: [(p['m'] - 1.2 * p['V']) * G, p['m'] - 1.2 * p['V'], 1.2 * p['V'] * G])

add(name='gravity_altitude', group='train', control=True, domain='aerospace', effect='weaker gravity at altitude', unit='mm²', ask='cord cross-section A',
    sample=lambda g: dict(m=U(g, 20, 400), h=I(g, 9, 28), n=I(g, 3, 6), s=I(g, 10, 40) * 10),
    x=lambda p, full: p['m'] * G * ((6371 / (6371 + p['h'])) ** 2 if full else 1) * p['n'] / p['s'],
    need=lambda x, p, full: p['m'] * G * ((6371 / (6371 + p['h'])) ** 2 if full else 1) * p['n'] / x <= p['s'],
    text=lambda p: f"A balloon carries an instrument package of mass {fmt(p['m'])} kg on a cord at an altitude of {p['h']} km. Gravity is 9.81 m/s² at sea level and weakens with altitude; the Earth's radius is 6371 km. The cord is sized with a safety factor of {p['n']} on the load, and the resulting stress must not exceed {p['s']} MPa.",
    relation='g(h) = 9.81 × (6371 / (6371 + h))² m/s², with h in km. Stress = safety factor × m g(h) / A.',
    trace=lambda p: [G * (6371 / (6371 + p['h'])) ** 2, (6371 / (6371 + p['h'])) ** 2, p['m'] * G * (6371 / (6371 + p['h'])) ** 2])


# ------------------------------------------------------------------ train, conflict
def _beam_w(h, p, full):           # tip deflection, mm; h, b in mm, L in m, F in kN, E, G in GPa
    F, L, b, hh = p['F'] * 1e3, p['L'], p['b'] / 1e3, h / 1e3
    return 1e3 * (4 * F * L ** 3 / (p['E'] * 1e9 * b * hh ** 3) + (6 * F * L / (5 * p['Gs'] * 1e9 * b * hh) if full else 0))
def _beam_s(g):
    L, E = U(g, .5, 1.6), U(g, 9.5, 14.); Gs, b = r3(E / float(g.uniform(13.5, 19)), 2), I(g, 9, 24) * 10
    h = L * 1e3 / float(g.uniform(2.5, 4)); F = U(g, 5, 60); q = dict(L=L, E=E, Gs=Gs, b=b, F=F)
    return dict(q, w=r3(_beam_w(h, q, True)))
add(name='beam_shear', group='train', domain='structures', effect='shear deflection', unit='mm', ask='beam depth h', sample=_beam_s,
    x=lambda p, full: root(lambda h: _beam_w(h, p, full) <= p['w'], 300.), need=lambda x, p, full: _beam_w(x, p, full) <= p['w'],
    text=lambda p: f"A short, deep glued-laminated timber cantilever of length L = {fmt(p['L'])} m and width b = {p['b']} mm carries a load F = {fmt(p['F'])} kN at its free end. Timber is soft in shear, so the tip deflection has a bending part and a shear part (shear factor 5/6 for the rectangular section). The moduli are E = {fmt(p['E'])} GPa and G = {fmt(p['Gs'])} GPa. The tip deflection must not exceed {fmt(p['w'])} mm.",
    relation='Tip deflection = 4 F L³ / (E b h³) + 6 F L / (5 G b h), where h is the beam depth.',
    trace=lambda p: (lambda h: [1e3 * 6 * p['F'] * 1e3 * p['L'] / (5 * p['Gs'] * 1e9 * p['b'] / 1e3 * h / 1e3)])(root(lambda h: _beam_w(h, p, False) <= p['w'], 300.)))

add(name='vessel_thick_wall', group='train', domain='pressure equipment', effect='stress peak at the inner surface of a thick wall', unit='mm', ask='wall thickness t',
    sample=lambda g: (lambda s: dict(r=I(g, 6, 60) * 5, s=s, p=r3(s * float(g.uniform(.13, .35)))))(I(g, 10, 30) * 10),
    x=lambda p, full: p['r'] * (math.sqrt((p['s'] + p['p']) / (p['s'] - p['p'])) - 1) if full else p['p'] * p['r'] / p['s'],
    need=lambda x, p, full: (p['p'] * ((p['r'] + x) ** 2 + p['r'] ** 2) / ((p['r'] + x) ** 2 - p['r'] ** 2) if full else p['p'] * p['r'] / x) <= p['s'],
    text=lambda p: f"A steel pressure cylinder has an inner radius r = {p['r']} mm and holds gas at p = {fmt(p['p'])} MPa. The wall is not thin compared with the radius, so the hoop stress is highest at the inner surface. This peak hoop stress must not exceed {p['s']} MPa.",
    relation='Peak hoop stress = p (R² + r²) / (R² − r²), where R = r + t is the outer radius.',
    trace=lambda p: [math.sqrt((p['s'] + p['p']) / (p['s'] - p['p'])), (p['s'] + p['p']) / (p['s'] - p['p']), p['r'] * math.sqrt((p['s'] + p['p']) / (p['s'] - p['p']))])

add(name='capacitor_stray', group='train', domain='electronics', effect='stray capacitance in parallel', unit='cm²', ask='plate area A',
    sample=lambda g: (lambda C: dict(C=C, Cs=r3(C * float(g.uniform(.08, .27)), 2), d=U(g, .1, 1., 2), er=U(g, 2, 9, 2)))(I(g, 10, 95)),
    x=lambda p, full: (p['C'] - (p['Cs'] if full else 0)) * 1e-12 * p['d'] * 1e-3 / (8.854e-12 * p['er']) * 1e4,
    need=lambda x, p, full: 8.854e-12 * p['er'] * x * 1e-4 / (p['d'] * 1e-3) * 1e12 + (p['Cs'] if full else 0) >= p['C'],
    text=lambda p: f"A parallel-plate capacitor has a plate gap d = {fmt(p['d'])} mm filled with a dielectric of relative permittivity {fmt(p['er'])} (ε0 = 8.854×10⁻¹² F/m). The mounting adds a fixed stray capacitance of {fmt(p['Cs'])} pF in parallel. The total capacitance between the terminals must be at least {p['C']} pF.",
    relation='Total capacitance = ε0 εr A / d + stray capacitance.', trace=lambda p: [p['C'] - p['Cs']])


def _gas(name, gas, B, Pr, eff):
    """compressibility factor Z from the second virial coefficient B at the sampled state; the text gives Z itself, which fits one relation only"""
    def sample(g): T, P = I(g, 280, 330), U(g, *Pr); return dict(n=I(g, 5, 95) * 10, T=T, P=P, Z=round(1 + B * P / (8.314 * T), 3))
    add(name=name, group='train', domain='gas storage', effect=eff, unit='L', ask='tank volume V', sample=sample,
        x=lambda p, full: (p['Z'] if full else 1) * p['n'] * 8.314 * p['T'] / (p['P'] * 1e6) * 1e3,
        need=lambda x, p, full: (p['Z'] if full else 1) * p['n'] * 8.314 * p['T'] / (x / 1e3) <= p['P'] * 1e6,
        text=lambda p: f"A storage tank must hold {p['n']} mol of {gas} at {p['T']} K without the pressure exceeding {fmt(p['P'])} MPa. At this pressure {gas} deviates from an ideal gas; its compressibility factor is Z = {fmt(p['Z'])} (R = 8.314 J/(mol K)).",
        relation='P V = Z n R T.', trace=lambda p: [p['Z'] * p['n'] * 8.314 * p['T'], p['Z'] * 8.314 * p['T'], p['Z'] * p['n']])
_gas('tank_methane', 'methane', -42., (4.6, 10.4), 'attraction between gas molecules')
_gas('tank_hydrogen', 'hydrogen', 14.4, (18, 50), 'finite size of gas molecules')

def _amp(p): t = math.radians(p['a']); return 1 + t ** 2 / 16 + 11 * t ** 4 / 3072
add(name='pendulum_amplitude', group='train', domain='mechanics', effect='longer period at large amplitude', unit='m', ask='pendulum length L',
    sample=lambda g: dict(a=U(g, 45, 80), T=U(g, 1.2, 4.5)),
    x=lambda p, full: G * (p['T'] / (2 * PI * (_amp(p) if full else 1))) ** 2,
    need=lambda x, p, full: 2 * PI * math.sqrt(x / G) * (_amp(p) if full else 1) >= p['T'],
    text=lambda p: f"A pendulum exhibit swings with an amplitude of {fmt(p['a'])}° and must have a period of at least {fmt(p['T'])} s (g = 9.81 m/s²). At this amplitude the period is longer than the small-angle value.",
    relation='Period = 2π √(L/g) × (1 + θ²/16 + 11 θ⁴/3072), with the amplitude θ in radians.', trace=lambda p: [_amp(p), _amp(p) - 1, 1 + math.radians(p['a']) ** 2 / 16, math.radians(p['a']) ** 2 / 16, p['T'] / _amp(p)])

def _hot(p): return 1 - p['b'] / 100 * (p['Tc'] - 25)
add(name='solar_temperature', group='train', domain='energy', effect='output lost when panels run hot', unit='m²', ask='panel area A',
    sample=lambda g: dict(P=U(g, 1, 50), Gi=I(g, 60, 100) * 10, e=U(g, 16, 23), Tc=I(g, 45, 70), b=U(g, .33, .46, 2)),
    x=lambda p, full: p['P'] * 1e3 / (p['Gi'] * p['e'] / 100 * (_hot(p) if full else 1)),
    need=lambda x, p, full: p['Gi'] * x * p['e'] / 100 * (_hot(p) if full else 1) >= p['P'] * 1e3,
    text=lambda p: f"A solar array must deliver {fmt(p['P'])} kW at an irradiance of {p['Gi']} W/m². The panels are {fmt(p['e'])}% efficient at 25 °C, but they run at {p['Tc']} °C and lose {fmt(p['b'])}% of their 25 °C output for each degree above 25 °C.",
    relation='Output = irradiance × A × efficiency × [1 − β (T − 25)], with β the fractional loss per degree.', trace=lambda p: [_hot(p), 1 - _hot(p), p['e'] * _hot(p), p['e'] / 100 * _hot(p)])

def _rt(p): return 1 + .00393 * (p['T'] - 20)
add(name='wire_temperature', group='train', domain='power distribution', effect='higher resistance of warm copper', unit='mm²', ask='conductor cross-section A',
    sample=lambda g: dict(I=I(g, 10, 120), L=I(g, 15, 200), T=I(g, 50, 85), dV=U(g, 3, 14)),
    x=lambda p, full: 2 * p['I'] * p['L'] * 1.72e-8 * (_rt(p) if full else 1) / p['dV'] * 1e6,
    need=lambda x, p, full: 2 * p['I'] * p['L'] * 1.72e-8 * (_rt(p) if full else 1) / (x * 1e-6) <= p['dV'],
    text=lambda p: f"A two-wire copper feeder carries {p['I']} A over a one-way distance of {p['L']} m. Copper has a resistivity of 1.72×10⁻⁸ Ω·m at 20 °C, and it rises by 0.00393 of this value per °C. The conductors run at {p['T']} °C. The voltage drop over the two wires together must not exceed {fmt(p['dV'])} V.",
    relation='Voltage drop = 2 I L ρ(T) / A, with ρ(T) = ρ20 [1 + 0.00393 (T − 20)].', trace=lambda p: [_rt(p), 1.72 * _rt(p), 1.72e-8 * _rt(p)])

def _kw(C): return (4 * C - 1) / (4 * C - 4) + .615 / C
add(name='spring_curvature', group='train', domain='machine elements', effect='stress rise from wire curvature', unit='mm', ask='wire diameter d',
    sample=lambda g: dict(C=U(g, 4, 9, 2), F=I(g, 5, 150) * 10, s=I(g, 30, 80) * 10),
    x=lambda p, full: math.sqrt(8 * p['F'] * p['C'] * (_kw(p['C']) if full else 1) / (PI * p['s'])),
    need=lambda x, p, full: 8 * p['F'] * p['C'] * (_kw(p['C']) if full else 1) / (PI * x * x) <= p['s'],
    text=lambda p: f"A helical compression spring has a spring index C = {fmt(p['C'])} (coil diameter divided by wire diameter) and carries a load of {p['F']} N. The curvature of the wire raises the shear stress above the plain torsion value (Wahl's correction). The shear stress must not exceed {p['s']} MPa.",
    relation='Shear stress = K × 8 F C / (π d²), with K = (4C − 1)/(4C − 4) + 0.615/C.', trace=lambda p: [_kw(p['C'])])

add(name='generator_cable_loss', group='train', domain='electrical', effect='power lost in the cable', unit='W', ask='generator power',
    sample=lambda g: (lambda R: dict(R=R, Rc=r3(R * float(g.uniform(.07, .28)), 2), I=U(g, 5, 60)))(U(g, 2, 25)),
    x=lambda p, full: p['I'] ** 2 * (p['R'] + (p['Rc'] if full else 0)),
    need=lambda x, p, full: x >= p['I'] ** 2 * (p['R'] + (p['Rc'] if full else 0)),
    text=lambda p: f"A generator feeds a heater with a resistance of {fmt(p['R'])} Ω through a cable whose total resistance is {fmt(p['Rc'])} Ω. The current must be {fmt(p['I'])} A. The cable also turns power into heat, and the generator has to supply it.",
    relation='Generator power = I² (R_heater + R_cable).', trace=lambda p: [p['R'] + p['Rc'], p['I'] ** 2 * p['Rc'], p['I'] ** 2 * (p['R'] + p['Rc'])])

add(name='solenoid_ends', group='train', domain='electromagnetics', effect='weaker field at the ends of a short coil', unit='turns', ask='number of turns N (a non-integer value is fine)',
    sample=lambda g: (lambda a, k, N: (lambda l: dict(a=a, l=l, Lh=r3(4e-7 * PI * N * N * PI * (a / 100) ** 2 / (l / 100 + .9 * a / 100) * 1e6)))(r3(a * k)))(U(g, 1, 4, 2), float(g.uniform(2.2, 6)), float(g.uniform(40, 400))),
    x=lambda p, full: math.sqrt(p['Lh'] * 1e-6 * (p['l'] + (.9 * p['a'] if full else 0)) / 100 / (4e-7 * PI * PI * (p['a'] / 100) ** 2)),
    need=lambda x, p, full: 4e-7 * PI * x * x * PI * (p['a'] / 100) ** 2 / ((p['l'] + (.9 * p['a'] if full else 0)) / 100) * 1e6 >= p['Lh'],
    text=lambda p: f"An air-core coil has a radius a = {fmt(p['a'])} cm and a length l = {fmt(p['l'])} cm (μ0 = 4π×10⁻⁷ H/m). The coil is not long compared with its radius, so its ends reduce the inductance (Wheeler's formula for a single-layer coil). The inductance must be at least {fmt(p['Lh'])} µH.",
    relation='Inductance = μ0 N² π a² / (l + 0.9 a).', trace=lambda p: [p['l'] + .9 * p['a'], .9 * p['a'], (p['l'] + .9 * p['a']) / 100])

add(name='exchanger_fouling', group='train', domain='heat transfer', effect='thermal resistance of deposits', unit='m²', ask='heat-exchanger area A',
    sample=lambda g: (lambda U0: dict(U=U0, Rf=r3(float(g.uniform(.08, .32)) / U0 * 1e4, 2), Q=I(g, 5, 90) * 10, dT=I(g, 12, 60)))(I(g, 30, 150) * 10),
    x=lambda p, full: p['Q'] * 1e3 * (1 / p['U'] + (p['Rf'] * 1e-4 if full else 0)) / p['dT'],
    need=lambda x, p, full: x * p['dT'] / (1 / p['U'] + (p['Rf'] * 1e-4 if full else 0)) >= p['Q'] * 1e3,
    text=lambda p: f"A heat exchanger must transfer {p['Q']} kW with a log-mean temperature difference of {p['dT']} K. The clean overall heat-transfer coefficient is {p['U']} W/(m² K). Deposits on the walls add a fouling resistance of {fmt(p['Rf'])}×10⁻⁴ m² K/W.",
    relation='Heat flow = A × ΔT_lm / (1/U_clean + R_fouling).', trace=lambda p: [1 / p['U'] + p['Rf'] * 1e-4, 1 / (1 / p['U'] + p['Rf'] * 1e-4), 1e3 * (1 / p['U'] + p['Rf'] * 1e-4), 1e4 * (1 / p['U'] + p['Rf'] * 1e-4)])

def _y(p): return p['k'] * p['v'] ** 2 / (p['mu'] * p['m'] * G)
add(name='runway_drag', group='train', domain='vehicles', effect='air drag that helps braking', unit='m', ask='track length',
    sample=lambda g: (lambda m, v, mu: dict(m=m, v=v, mu=mu, k=r3(float(g.uniform(.16, .6)) * mu * m * G / v ** 2)))(I(g, 40, 250) * 10, I(g, 35, 90), U(g, .3, .8, 2)),
    x=lambda p, full: p['m'] / (2 * p['k']) * math.log(1 + _y(p)) if full else p['v'] ** 2 / (2 * p['mu'] * G),
    need=lambda x, p, full: x >= (p['m'] / (2 * p['k']) * math.log(1 + _y(p)) if full else p['v'] ** 2 / (2 * p['mu'] * G)),
    text=lambda p: f"A test vehicle of mass m = {p['m']} kg must brake to a stop from {p['v']} m/s on a track with a friction coefficient μ = {fmt(p['mu'])} (g = 9.81 m/s²). Air drag, D = k v² with k = {fmt(p['k'])} kg/m, also slows it down. The track must be long enough for the vehicle to stop.",
    relation='Stopping distance = (m / (2k)) ln(1 + k v² / (μ m g)).', trace=lambda p: [1 + _y(p), math.log(1 + _y(p)), _y(p)])

def _rad(p): return p['e'] * 5.67e-8 * (p['Ts'] ** 4 - p['Ta'] ** 4)
add(name='radiation_loss', group='train', domain='heat transfer', effect='heat radiated by the hot surface', unit='W', ask='heater power',
    sample=lambda g: dict(A=U(g, .05, 1.2, 2), Ts=I(g, 34, 56) * 10, Ta=I(g, 285, 300), h=I(g, 8, 25), e=U(g, .3, .95, 2)),
    x=lambda p, full: p['A'] * (p['h'] * (p['Ts'] - p['Ta']) + (_rad(p) if full else 0)), need=lambda x, p, full: x >= p['A'] * (p['h'] * (p['Ts'] - p['Ta']) + (_rad(p) if full else 0)),
    text=lambda p: f"A plate with a surface area of {fmt(p['A'])} m² must be held at {p['Ts']} K in a room at {p['Ta']} K. It loses heat by convection, with h = {p['h']} W/(m² K), and by radiation, with an emissivity of {fmt(p['e'])}. The heater has to make up the whole loss.",
    relation='Loss = A [h (Ts − Ta) + ε σ (Ts⁴ − Ta⁴)], with σ = 5.67×10⁻⁸ W/(m² K⁴).', trace=lambda p: [_rad(p), p['A'] * _rad(p), p['h'] * (p['Ts'] - p['Ta']) + _rad(p)])

add(name='rocket_gravity', group='train', domain='aerospace', effect='gravity loss during the burn', unit='kg', ask='propellant mass',
    sample=lambda g: dict(mf=I(g, 6, 90) * 10, ve=I(g, 21, 32) * 100, tb=I(g, 15, 50), dv=I(g, 9, 24) * 100),
    x=lambda p, full: p['mf'] * (math.exp((p['dv'] + (G * p['tb'] if full else 0)) / p['ve']) - 1),
    need=lambda x, p, full: p['ve'] * math.log(1 + x / p['mf']) - (G * p['tb'] if full else 0) >= p['dv'],
    text=lambda p: f"A sounding rocket stage has a burnout mass of {p['mf']} kg and an exhaust velocity of {p['ve']} m/s. It climbs vertically and burns for {p['tb']} s, and gravity (g = 9.81 m/s²) slows it during the burn. It must reach {p['dv']} m/s at burnout.",
    relation='Burnout velocity = v_e ln((m_burnout + m_propellant) / m_burnout) − g t_burn.', trace=lambda p: [G * p['tb'], p['dv'] + G * p['tb'], (p['dv'] + G * p['tb']) / p['ve']])

def _fld(p): return p['f'] * p['L'] / (p['D'] / 1e3)
add(name='pipe_fittings', group='train', domain='fluids', effect='losses in bends and valves', unit='m', ask='pump head',
    sample=lambda g: (lambda D, f, L: dict(D=D, f=f, L=L, v=U(g, 1, 3.2, 2), K=r3(float(g.uniform(.12, .75)) * f * L / (D / 1e3), 2)))(I(g, 4, 20) * 10, U(g, .018, .03, 2), I(g, 15, 120)),
    x=lambda p, full: (_fld(p) + (p['K'] if full else 0)) * p['v'] ** 2 / (2 * G), need=lambda x, p, full: x >= (_fld(p) + (p['K'] if full else 0)) * p['v'] ** 2 / (2 * G),
    text=lambda p: f"A pump moves water at {fmt(p['v'])} m/s through {p['L']} m of pipe with an inner diameter of {p['D']} mm and a friction factor f = {fmt(p['f'])} (g = 9.81 m/s²). The line also has bends and valves whose loss coefficients add up to ΣK = {fmt(p['K'])}. The pump has to overcome all of these losses.",
    relation='Head loss = (f L / D + ΣK) v² / (2g).', trace=lambda p: [_fld(p) + p['K'], p['K'] * p['v'] ** 2 / (2 * G)])

def _yi(p): return 2 * PI * p['k'] * p['R']
add(name='insulation_curvature', group='train', domain='heat transfer', effect='heat spreading outward around the pipe', unit='mm', ask='insulation thickness t',
    sample=lambda g: (lambda k: dict(r=I(g, 10, 80), k=k, R=r3(float(g.uniform(.3, .95)) / (2 * PI * k))))(U(g, .028, .065, 2)),
    x=lambda p, full: p['r'] * (math.exp(_yi(p)) - 1) if full else p['r'] * _yi(p),
    need=lambda x, p, full: (math.log(1 + x / p['r']) if full else x / p['r']) / (2 * PI * p['k']) >= p['R'],
    text=lambda p: f"A pipe with an outer radius r = {p['r']} mm is wrapped with insulation of conductivity k = {fmt(p['k'])} W/(m K). Heat spreads outward around the pipe, so the area it passes through grows with the radius. The insulation must provide a thermal resistance of at least {fmt(p['R'])} m K/W per metre of pipe.",
    relation='Resistance per metre = ln((r + t)/r) / (2π k).', trace=lambda p: [math.exp(_yi(p)), p['r'] * math.exp(_yi(p))])

add(name='mosfet_velocity', group='train', domain='electronics', effect='carrier velocity saturation', unit='µm', ask='channel width W',
    sample=lambda g: (lambda V: dict(L=U(g, .18, .8, 2), I=U(g, .1, 4, 2), V=V, u=I(g, 15, 45) * 10, E=r3(V / float(g.uniform(.08, .21)), 2)))(U(g, .15, .5, 2)),
    x=lambda p, full: 2 * p['I'] * 1e3 * p['L'] / (p['u'] * p['V'] ** 2) * (1 + (p['V'] / p['E'] if full else 0)),
    need=lambda x, p, full: .5 * p['u'] * x / p['L'] * p['V'] ** 2 / (1 + (p['V'] / p['E'] if full else 0)) >= p['I'] * 1e3,
    text=lambda p: f"An NMOS transistor with a channel length L = {fmt(p['L'])} µm must carry at least {fmt(p['I'])} mA in saturation at an overdrive voltage V_ov = {fmt(p['V'])} V, with µCox = {p['u']} µA/V². The channel is short, so the carriers approach their velocity limit; the critical voltage E_c L = {fmt(p['E'])} V is the overdrive at which this halves the long-channel current.",
    relation='Drain current = ½ µCox (W/L) V_ov² / (1 + V_ov / (E_c L)).', trace=lambda p: [1 + p['V'] / p['E'], p['V'] / p['E']])

add(name='rope_self_weight', group='train', domain='mining', effect='weight of the rope itself', unit='mm²', ask='rope cross-section A',
    sample=lambda g: dict(L=I(g, 30, 95) * 10, W=I(g, 10, 200), s=I(g, 20, 34) * 10),
    x=lambda p, full: p['W'] * 1e3 / (p['s'] - (7850 * G * p['L'] / 1e6 if full else 0)), need=lambda x, p, full: p['W'] * 1e3 / x + (7850 * G * p['L'] / 1e6 if full else 0) <= p['s'],
    text=lambda p: f"A mine hoist rope of length L = {p['L']} m lifts a load of {p['W']} kN. The rope steel has a density of 7850 kg/m³ (g = 9.81 m/s²), and the top of the rope also carries the weight of the rope itself. The stress at the top of the rope must not exceed {p['s']} MPa.",
    relation='Stress at the top = load / A + ρ g L.', trace=lambda p: [7850 * G * p['L'] / 1e6, 7850 * G * p['L'], p['s'] - 7850 * G * p['L'] / 1e6])

add(name='heater_internal_gain', group='train', domain='buildings', effect='heat given off by people and equipment', unit='W', ask='heater power',
    sample=lambda g: (lambda K, d: dict(K=K, d=d, Gn=r3(K * d * float(g.uniform(.1, .33)), 2)))(I(g, 4, 60) * 5, I(g, 12, 38)),
    x=lambda p, full: p['K'] * p['d'] - (p['Gn'] if full else 0), need=lambda x, p, full: x + (p['Gn'] if full else 0) >= p['K'] * p['d'],
    text=lambda p: f"A workshop loses heat to the outside at a rate of {p['K']} W per kelvin of temperature difference and must be kept {p['d']} K warmer than outdoors. People and equipment inside give off {fmt(p['Gn'])} W of heat all the time.",
    relation='Heater power + internal heat = loss rate × temperature difference.', trace=lambda p: [p['K'] * p['d'] - p['Gn']])

def _gm(p): return 1 / math.sqrt(1 - p['b'] ** 2)
add(name='electron_relativity', group='train', domain='instruments', effect='relativistic rise of the kinetic energy', unit='W', ask='beam power',
    sample=lambda g: dict(b=U(g, .34, .68), i=U(g, .5, 40)),
    x=lambda p, full: p['i'] * 511 * (_gm(p) - 1 if full else p['b'] ** 2 / 2), need=lambda x, p, full: x / p['i'] >= 511 * (_gm(p) - 1 if full else p['b'] ** 2 / 2),
    text=lambda p: f"An electron gun must deliver a beam current of {fmt(p['i'])} mA with the electrons moving at {fmt(p['b'])} times the speed of light. The rest energy of an electron is 511 keV. At this speed the kinetic energy is clearly larger than ½ m v². The power supply has to deliver the kinetic energy of the beam.",
    relation='Beam power = I × 511 kV × (1/√(1 − β²) − 1), with β = v/c (1 mA × 1 kV = 1 W).', trace=lambda p: [_gm(p), _gm(p) - 1, 511 * (_gm(p) - 1), 1 - p['b'] ** 2, math.sqrt(1 - p['b'] ** 2)])

add(name='spring_own_mass', group='train', domain='vibration', effect='inertia of the spring itself', unit='N/m', ask='spring stiffness k',
    sample=lambda g: (lambda m: dict(m=m, ms=r3(m * float(g.uniform(.3, 1.05))), f=U(g, 1.5, 12, 2)))(U(g, 5, 200)),
    x=lambda p, full: (2 * PI * p['f']) ** 2 * (p['m'] + (p['ms'] / 3 if full else 0)), need=lambda x, p, full: math.sqrt(x / (p['m'] + (p['ms'] / 3 if full else 0))) / (2 * PI) >= p['f'],
    text=lambda p: f"A machine with a mass of {fmt(p['m'])} kg rests on a steel coil spring that has a mass of {fmt(p['ms'])} kg itself. The spring moves along with the machine, and one third of its mass counts as moving mass. The natural frequency of the machine on the spring must be at least {fmt(p['f'])} Hz.",
    relation='Natural frequency = √(k / (m + m_spring/3)) / (2π).', trace=lambda p: [p['m'] + p['ms'] / 3, p['ms'] / 3])

def _wh(p): return 2.2 * p['D'] / (p['E'] * p['e'])
def _wh_s(g):
    E, D = (210, 170, 100)[I(g, 0, 2)], I(g, 10, 120) * 10; return dict(L=I(g, 20, 400) * 10, D=D, E=E, e=r3(2.2 * D / (E * float(g.uniform(.3, 1.2))), 2))
add(name='water_hammer', group='train', domain='pipelines', effect='pressure wave slowed by the elastic pipe wall', unit='s', ask='closing time of the valve', sample=_wh_s,
    x=lambda p, full: 2 * p['L'] / 1480 * math.sqrt(1 + (_wh(p) if full else 0)), need=lambda x, p, full: x * 1480 / math.sqrt(1 + (_wh(p) if full else 0)) >= 2 * p['L'],
    text=lambda p: f"The valve at the end of a water pipeline of length {p['L']} m must not close faster than a pressure wave takes to run to the far end of the pipe and back. In a rigid pipe the wave would travel at 1480 m/s. The metal wall gives way a little, which slows the wave. The pipe has expansion joints along its length, an inner diameter D = {p['D']} mm, a wall thickness e = {fmt(p['e'])} mm and an elastic modulus E = {p['E']} GPa, and water has a bulk modulus K = 2.2 GPa.",
    relation='Closing time = 2 L / c, with the wave speed c = 1480 / √(1 + K D / (E e)) in m/s.', trace=lambda p: [1 + _wh(p), math.sqrt(1 + _wh(p)), 1480 / math.sqrt(1 + _wh(p)), _wh(p)])

def _co(p): return p['lc'] * 10 / p['mu']
add(name='core_reluctance', group='train', domain='electromagnetics', effect='magnetic resistance of the iron core', unit='A', ask='number of ampere-turns N × I',
    sample=lambda g: (lambda gap, lc: dict(B=U(g, .3, 1.4), gap=gap, lc=lc, mu=r3(lc * 10 / (gap * float(g.uniform(.09, .36))))))(U(g, .8, 5, 2), I(g, 20, 120)),
    x=lambda p, full: p['B'] / (4e-7 * PI) * (p['gap'] + (_co(p) if full else 0)) / 1e3, need=lambda x, p, full: x * 4e-7 * PI / ((p['gap'] + (_co(p) if full else 0)) / 1e3) >= p['B'],
    text=lambda p: f"An electromagnet has an air gap of {fmt(p['gap'])} mm and an iron core with a mean path length of {p['lc']} cm and a relative permeability of {fmt(p['mu'])} (μ0 = 4π×10⁻⁷ H/m). The core uses up part of the ampere-turns as well. The flux density, the same in the core and in the gap, must be at least {fmt(p['B'])} T.",
    relation='N I = (B / μ0) × (gap + l_core / μr).', trace=lambda p: [_co(p), _co(p) / 10, _co(p) / 1e3, p['gap'] + _co(p), (p['gap'] + _co(p)) / 1e3, p['B'] / (4e-7 * PI) * _co(p) / 1e3])

def _sh_s(g):
    D0 = LU(g, 50, 5000); D = r3(D0 / float(math.exp(g.uniform(math.log(20), math.log(800)))), 2); return dict(D0=D0, D=D, mu=U(g, .08, .9, 2), Bf=r3(math.exp(float(g.uniform(.09, .33)) * math.log(D0 / D)), 3))
add(name='shield_buildup', group='train', domain='radiation protection', effect='radiation scattered inside the wall', unit='cm', ask='wall thickness', sample=_sh_s,
    x=lambda p, full: math.log((p['Bf'] if full else 1) * p['D0'] / p['D']) / p['mu'], need=lambda x, p, full: (p['Bf'] if full else 1) * p['D0'] * math.exp(-p['mu'] * x) <= p['D'],
    text=lambda p: f"A shielding wall must reduce the gamma dose rate from {fmt(p['D0'])} µSv/h to at most {fmt(p['D'])} µSv/h. The wall material has a linear attenuation coefficient of {fmt(p['mu'])} per cm. Radiation scattered inside the wall adds to the dose behind it; for this case the build-up factor is {fmt(p['Bf'])}.",
    relation='Dose rate behind the wall = B D0 e^(−μ t), with the build-up factor B.', trace=lambda p: [p['Bf'] * p['D0'], p['Bf'] * p['D0'] / p['D'], math.log(p['Bf'] * p['D0'] / p['D']), math.log(p['Bf'])])

add(name='tank_falling_level', group='train', domain='hydraulics', effect='outflow slowing down as the tank empties', unit='s', ask='opening time of the valve',
    sample=lambda g: (lambda h1: dict(A=U(g, .5, 40), k=LU(g, .002, .05), h1=h1, h2=r3(h1 * float(g.uniform(.08, .7)))))(U(g, 1.2, 6)),
    x=lambda p, full: 2 * p['A'] * (math.sqrt(p['h1']) - math.sqrt(p['h2'])) / p['k'] if full else p['A'] * (p['h1'] - p['h2']) / (p['k'] * math.sqrt(p['h1'])),
    need=lambda x, p, full: (max(0., math.sqrt(p['h1']) - p['k'] * x / (2 * p['A'])) ** 2 if full else p['h1'] - p['k'] * math.sqrt(p['h1']) * x / p['A']) <= p['h2'],
    text=lambda p: f"A water tank with a surface area of {fmt(p['A'])} m² is drained through a valve at its bottom. The outflow is k √h, with k = {fmt(p['k'])} m^2.5/s and h the height of the water above the valve in metres, so it slows down as the tank empties. By the time the valve closes again, the level must have fallen from {fmt(p['h1'])} m to {fmt(p['h2'])} m.",
    relation='Time = 2 A (√h1 − √h2) / k.', trace=lambda p: [math.sqrt(p['h2']), math.sqrt(p['h1']) - math.sqrt(p['h2']), 2 * (math.sqrt(p['h1']) - math.sqrt(p['h2'])), 2 * p['A'] / p['k']])

add(name='acid_dissociation', group='train', domain='chemistry', effect='acid that stays undissociated', unit='mmol/L', ask='total acid concentration',
    sample=lambda g: (lambda Ka: dict(Ka=Ka, h=r3(Ka * float(g.uniform(.09, .42)))))(U(g, .5, 60)),
    x=lambda p, full: p['h'] + (p['h'] ** 2 / p['Ka'] if full else 0), need=lambda x, p, full: ((-p['Ka'] + math.sqrt(p['Ka'] ** 2 + 4 * p['Ka'] * x)) / 2 if full else x) >= p['h'] * (1 - 1e-12),
    text=lambda p: f"A cleaning bath needs a hydrogen-ion concentration of at least {fmt(p['h'])} mmol/L. It is prepared with a weak acid that can release one hydrogen ion per molecule. Its acid dissociation constant is Ka = {fmt(p['Ka'])} mmol/L, so part of the acid stays undissociated.",
    relation='Ka = h² / (C − h), with the total acid concentration C and the hydrogen-ion concentration h.', trace=lambda p: [p['h'] ** 2 / p['Ka'], 1 + p['h'] / p['Ka'], p['h'] ** 2])

add(name='mirror_obstruction', group='train', domain='optics', effect='shadow of the secondary mirror', unit='mm', ask='diameter of the main mirror',
    sample=lambda g: (lambda D, q: (lambda d: dict(d=d, S=r3(PI / 4 * (D * D - d * d) / 100)))(r3(D * q)))(float(g.uniform(120, 1500)), float(g.uniform(.38, .62))),
    x=lambda p, full: math.sqrt(400 * p['S'] / PI + (p['d'] ** 2 if full else 0)), need=lambda x, p, full: PI * (x * x - (p['d'] ** 2 if full else 0)) / 400 >= p['S'],
    text=lambda p: f"A reflecting telescope needs a light-collecting area of at least {fmt(p['S'])} cm². Its round secondary mirror, {fmt(p['d'])} mm in diameter, sits in front of the round main mirror and shades the middle of it.",
    relation='Collecting area = π (D² − d²) / 4, with the diameters D and d of the two mirrors.', trace=lambda p: [p['d'] ** 2, p['d'] ** 2 / 100, PI * p['d'] ** 2 / 4, PI * p['d'] ** 2 / 400, p['S'] + PI * p['d'] ** 2 / 400, 100 * p['S'] + PI * p['d'] ** 2 / 4, 400 * p['S'] / PI + p['d'] ** 2])

def _om(n): return 2 * PI * n / 60
add(name='flywheel_residual', group='train', domain='energy storage', effect='energy still in the flywheel at the lower speed', unit='kg·m²', ask='moment of inertia J',
    sample=lambda g: (lambda n1: dict(E=U(g, 20, 3000), n1=n1, n2=int(round(n1 * float(g.uniform(.3, .6)) / 50)) * 50))(I(g, 20, 180) * 100),
    x=lambda p, full: 2e3 * p['E'] / (_om(p['n1']) ** 2 - (_om(p['n2']) ** 2 if full else 0)), need=lambda x, p, full: .5 * x * (_om(p['n1']) ** 2 - (_om(p['n2']) ** 2 if full else 0)) >= 1e3 * p['E'],
    text=lambda p: f"A flywheel must deliver {fmt(p['E'])} kJ while it slows down from {p['n1']} to {p['n2']} revolutions per minute. At the lower speed it still holds part of its energy.",
    relation='Delivered energy = ½ J (ω1² − ω2²), with ω = 2π n / 60 in rad/s.', trace=lambda p: [_om(p['n2']), _om(p['n2']) ** 2, _om(p['n1']) ** 2 - _om(p['n2']) ** 2, p['n1'] ** 2 - p['n2'] ** 2])

add(name='expansion_frame', group='train', domain='mechanical design', effect='thermal expansion of the frame', unit='mm', ask='gap at the start',
    sample=lambda g: (lambda a: dict(L=U(g, .4, 12), a=a, f=r3(a * float(g.uniform(.08, .3)), 2), dT=I(g, 20, 90)))(U(g, 16, 120)),
    x=lambda p, full: p['L'] * (p['a'] - (p['f'] if full else 0)) * p['dT'] / 1e3, need=lambda x, p, full: x + (p['L'] * p['f'] * p['dT'] / 1e3 if full else 0) >= p['L'] * p['a'] * p['dT'] / 1e3,
    text=lambda p: f"A bar of length {fmt(p['L'])} m lies in a frame, with a small gap between one end of the bar and the frame. The bar has a thermal expansion coefficient of {fmt(p['a'])}×10⁻⁶ per K. The frame expands along the same length as well, with a coefficient of {fmt(p['f'])}×10⁻⁶ per K. When both warm up by {p['dT']} K, the bar must not press against the frame.",
    relation='Gap = (α_bar − α_frame) L ΔT.', trace=lambda p: [p['a'] - p['f'], (p['a'] - p['f']) * p['dT'], (p['a'] - p['f']) * p['L'], p['L'] * p['f'] * p['dT'] / 1e3])

add(name='tube_end_correction', group='train', domain='acoustics', effect='air vibrating beyond the open end', unit='cm', ask='length of the tube',
    sample=lambda g: (lambda L, q: (lambda r: dict(r=r, f=r3(343 / (4 * (L + .61 * r / 1e3)))))(r3(q * L / .61 * 1e3, 2)))(float(g.uniform(.12, 1.6)), float(g.uniform(.08, .3))),
    x=lambda p, full: 100 * (343 / (4 * p['f']) - (.61 * p['r'] / 1e3 if full else 0)), need=lambda x, p, full: 343 / (4 * (x / 100 + (.61 * p['r'] / 1e3 if full else 0))) <= p['f'],
    text=lambda p: f"A wide resonator tube, closed at one end, must have a fundamental frequency of at most {fmt(p['f'])} Hz (speed of sound 343 m/s). Its inner radius is {fmt(p['r'])} mm. The air just beyond the open end vibrates too, so the tube acts as if it were longer by 0.61 times its radius.",
    relation='Fundamental frequency = v / (4 (L + 0.61 r)).', trace=lambda p: [.61 * p['r'], .061 * p['r'], .61e-3 * p['r']])

add(name='wall_surface_film', group='train', domain='buildings', effect='insulation by the air films on both surfaces', unit='mm', ask='insulation thickness',
    sample=lambda g: (lambda Rs: dict(Rs=Rs, k=U(g, .022, .06, 2), R=r3(Rs * (1 + 1 / float(g.uniform(.08, .32))))))(U(g, .12, .3, 2)),
    x=lambda p, full: 1e3 * p['k'] * (p['R'] - (p['Rs'] if full else 0)), need=lambda x, p, full: x / 1e3 / p['k'] + (p['Rs'] if full else 0) >= p['R'],
    text=lambda p: f"A wall must have a total thermal resistance of at least {fmt(p['R'])} m² K/W. It consists of an insulation layer with a conductivity of {fmt(p['k'])} W/(m K). The still air on its two surfaces insulates as well and contributes {fmt(p['Rs'])} m² K/W in total.",
    relation='Total resistance = t / k + resistance of the air films.', trace=lambda p: [p['R'] - p['Rs']])


# ------------------------------------------------------------------ near transfer: engineering problems never used in RL
add(name='shaft_notch', group='near', domain='machine elements', effect='stress concentration at the fillet', unit='mm', ask='shaft diameter d',
    sample=lambda g: dict(T=I(g, 5, 200) * 10, k=U(g, 1.35, 2.1, 3), s=I(g, 5, 16) * 10),
    x=lambda p, full: (16 * p['T'] * 1e3 * (p['k'] if full else 1) / (PI * p['s'])) ** (1 / 3), need=lambda x, p, full: 16 * p['T'] * 1e3 * (p['k'] if full else 1) / (PI * x ** 3) <= p['s'],
    text=lambda p: f"A stepped shaft transmits a torque of {p['T']} N·m. The fillet at the step concentrates the stress, with a stress concentration factor of {fmt(p['k'])}. The peak shear stress must not exceed {p['s']} MPa.",
    relation='Peak shear stress = K_t × 16 T / (π d³).', trace=lambda p: [p['k'] * p['T'], p['k'] * 16 * p['T'], p['s'] / p['k']])

def _eta(p): return math.tanh(p['mL']) / p['mL']
add(name='fin_efficiency', group='near', domain='heat transfer', effect='fins cooling toward their tips', unit='cm²', ask='fin area A',
    sample=lambda g: dict(Q=I(g, 5, 90), h=I(g, 12, 70), dT=I(g, 20, 70), mL=U(g, .5, 1.3, 2)),
    x=lambda p, full: p['Q'] / ((_eta(p) if full else 1) * p['h'] * p['dT']) * 1e4, need=lambda x, p, full: (_eta(p) if full else 1) * p['h'] * x / 1e4 * p['dT'] >= p['Q'],
    text=lambda p: f"Straight aluminium fins must shed {p['Q']} W into air with a heat-transfer coefficient h = {p['h']} W/(m² K). The base of the fins is {p['dT']} K hotter than the air, and the fins get cooler toward their tips; for their shape and material mL = {fmt(p['mL'])}.",
    relation='Heat shed = η h A ΔT, with fin efficiency η = tanh(mL)/(mL).', trace=lambda p: [_eta(p), math.tanh(p['mL'])])

add(name='belt_centrifugal', group='near', domain='machine elements', effect='belt tension used up by circular motion', unit='mm²', ask='belt cross-section A',
    sample=lambda g: (lambda v, rho: dict(v=v, rho=rho, s=r3(rho * v * v / 1e6 / float(g.uniform(.1, .33)), 2), P=U(g, 2, 40), q=U(g, .45, .7, 2)))(I(g, 16, 34), I(g, 95, 130) * 10),
    x=lambda p, full: p['P'] * 1e3 / ((p['s'] * 1e6 - (p['rho'] * p['v'] ** 2 if full else 0)) * p['v'] * p['q']) * 1e6,
    need=lambda x, p, full: (p['s'] * 1e6 - (p['rho'] * p['v'] ** 2 if full else 0)) * x / 1e6 * p['v'] * p['q'] >= p['P'] * 1e3,
    text=lambda p: f"A flat belt runs at {p['v']} m/s and must transmit {fmt(p['P'])} kW. The belt material has a density of {p['rho']} kg/m³ and an allowable stress of {fmt(p['s'])} MPa. At this speed part of the stress is used up by keeping the belt on its curved path. The grip term 1 − e^(−μθ) is {fmt(p['q'])}.",
    relation='Power = (σ_allow − ρ v²) A v (1 − e^(−μθ)).', trace=lambda p: [p['rho'] * p['v'] ** 2, p['rho'] * p['v'] ** 2 / 1e6, p['s'] - p['rho'] * p['v'] ** 2 / 1e6, p['s'] * 1e6 - p['rho'] * p['v'] ** 2])

add(name='orifice_contraction', group='near', domain='fluids', effect='contraction of the jet', unit='mm²', ask='orifice area A',
    sample=lambda g: dict(Q=U(g, .3, 12), dp=I(g, 5, 80) * 5, c=U(g, .6, .85, 2)),
    x=lambda p, full: p['Q'] / 1e3 / ((p['c'] if full else 1) * math.sqrt(2 * p['dp'])) * 1e6, need=lambda x, p, full: (p['c'] if full else 1) * x / 1e6 * math.sqrt(2 * p['dp']) >= p['Q'] / 1e3,
    text=lambda p: f"An orifice must pass {fmt(p['Q'])} L/s of water (density 1000 kg/m³) at a pressure difference of {p['dp']} kPa. The jet contracts after the opening, so the discharge coefficient is {fmt(p['c'])}.",
    relation='Flow = C_d A √(2 Δp / ρ).', trace=lambda p: [p['c'] * math.sqrt(2 * p['dp'])])

add(name='capacitor_resistance', group='near', domain='electronics', effect='voltage lost across the internal resistance of the capacitor', unit='F', ask='capacitance C',
    sample=lambda g: (lambda i, dV: dict(i=i, dV=dV, t=I(g, 2, 90), R=r3(1e3 * dV / i * float(g.uniform(.1, .36)), 2)))(U(g, .5, 20, 2), U(g, .5, 6, 2)),
    x=lambda p, full: p['i'] * p['t'] / (p['dV'] - (p['i'] * p['R'] / 1e3 if full else 0)), need=lambda x, p, full: p['i'] * p['t'] / x + (p['i'] * p['R'] / 1e3 if full else 0) <= p['dV'],
    text=lambda p: f"A backup capacitor must supply a constant current of {fmt(p['i'])} A for {p['t']} s after a power failure. In this time the voltage at its terminals may fall by at most {fmt(p['dV'])} V. This includes the drop that appears at once across its internal resistance of {fmt(p['R'])} mΩ.",
    relation='Voltage drop = I t / C + I R.', trace=lambda p: [p['i'] * p['R'] / 1e3, p['i'] * p['R'], p['dV'] - p['i'] * p['R'] / 1e3])

def _zeta(Bi):
    lo, hi = 1e-6, PI / 2 - 1e-9
    for _ in range(80):
        m = (lo + hi) / 2; lo, hi = (m, hi) if m * math.tan(m) < Bi else (lo, m)
    z = (lo + hi) / 2; return z, 4 * math.sin(z) / (2 * z + math.sin(2 * z))
def _cool_s(g):
    L, k, Bi = I(g, 15, 60), I(g, 15, 60), float(g.uniform(.35, 1.4)); h = r3(Bi * k / (L / 1e3)); z, C = _zeta(h * L / 1e3 / k)
    return dict(L=L, k=k, h=h, rc=U(g, 3.3, 4.1, 2), th=U(g, .1, .4, 2), z=r3(z, 4), C=r3(C, 4))
add(name='cooling_gradient', group='near', domain='heat transfer', effect='centre of the plate lagging behind its surface', unit='s', ask='cooling time t', sample=_cool_s,
    x=lambda p, full: (math.log(p['C'] / p['th']) * p['rc'] * 1e6 * (p['L'] / 1e3) ** 2 / (p['z'] ** 2 * p['k'])) if full else p['rc'] * 1e6 * p['L'] / 1e3 / p['h'] * math.log(1 / p['th']),
    need=lambda x, p, full: (p['C'] * math.exp(-p['z'] ** 2 * p['k'] * x / (p['rc'] * 1e6 * (p['L'] / 1e3) ** 2)) if full else math.exp(-p['h'] * x / (p['rc'] * 1e6 * p['L'] / 1e3))) <= p['th'],
    text=lambda p: f"A steel plate of half-thickness L = {p['L']} mm is quenched in oil with a surface heat-transfer coefficient h = {fmt(p['h'])} W/(m² K). The steel has a conductivity k = {p['k']} W/(m K) and a volumetric heat capacity ρc = {fmt(p['rc'])} MJ/(m³ K). The plate is thick enough that its centre lags behind its surface; for this case ζ = {fmt(p['z'])} and C = {fmt(p['C'])}. The centre must cool until its remaining temperature difference to the oil is {fmt(p['th'])} of the starting difference.",
    relation='Centre temperature ratio = C exp(−ζ² k t / (ρc L²)).', trace=lambda p: [math.log(p['C'] / p['th']), p['C'] / p['th'], p['z'] ** 2])

add(name='lift_buoyancy', group='near', domain='marine', effect='buoyancy of water', unit='mm²', ask='rope cross-section A',
    sample=lambda g: dict(m=I(g, 5, 200) * 50, rho=I(g, 23, 78) * 100, n=I(g, 4, 8), s=I(g, 8, 18) * 100),
    x=lambda p, full: p['m'] * G * ((1 - 1000 / p['rho']) if full else 1) * p['n'] / p['s'], need=lambda x, p, full: p['m'] * G * ((1 - 1000 / p['rho']) if full else 1) * p['n'] / x <= p['s'],
    text=lambda p: f"A crane slowly lifts a solid block with mass {p['m']} kg and density {p['rho']} kg/m³ that stays fully under water (density 1000 kg/m³, g = 9.81 m/s²). The water carries part of the weight. The rope is sized with a safety factor of {p['n']} on the net load, and the resulting stress must not exceed {p['s']} MPa.",
    relation='Net load = m g (1 − ρ_water / ρ_block). Stress = safety factor × net load / A.', trace=lambda p: [1 - 1000 / p['rho'], p['m'] * G * (1 - 1000 / p['rho']), p['m'] * (1 - 1000 / p['rho'])])

add(name='strut_end_fixity', group='near', domain='structures', effect='support from partly fixed ends', unit='mm', ask='strut diameter d',
    sample=lambda g: dict(L=U(g, .8, 4, 2), P=I(g, 5, 150), n=U(g, 2, 4, 2), K=U(g, .65, .85, 2)),
    x=lambda p, full: (64 * p['n'] * p['P'] * 1e3 * ((p['K'] if full else 1) * p['L']) ** 2 / (PI ** 3 * 200e9)) ** .25 * 1e3,
    need=lambda x, p, full: PI ** 2 * 200e9 * PI * (x / 1e3) ** 4 / 64 / ((p['K'] if full else 1) * p['L']) ** 2 >= p['n'] * p['P'] * 1e3,
    text=lambda p: f"A solid round steel strut of length L = {fmt(p['L'])} m carries a compressive load of {p['P']} kN (E = 200 GPa). Its ends are partly fixed, so its effective length is only {fmt(p['K'])} times its real length. The buckling load must be at least {fmt(p['n'])} times the load it carries.",
    relation='Buckling load = π² E I / (K L)², with I = π d⁴ / 64.', trace=lambda p: [p['K'] * p['L'], (p['K'] * p['L']) ** 2, p['K'] ** 2])


# ------------------------------------------------------------------ far transfer: everyday word problems never used in RL
ITEMS = ('notebooks', 'plants', 'lamps', 'mugs', 'cushions', 'board games', 'towels', 'picture frames')
NAMES = ('Mia', 'Omar', 'Lena', 'Jonas', 'Priya', 'Diego', 'Hana', 'Theo')
def _item(g): return ITEMS[I(g, 0, len(ITEMS) - 1)], NAMES[I(g, 0, len(NAMES) - 1)]

add(name='shopping_tax', group='far', domain='everyday', effect='sales tax', unit='dollars', ask='amount of money needed',
    sample=lambda g: (lambda it: dict(n=I(g, 2, 24), c=U(g, 3, 60), t=I(g, 7, 20), item=it[0], who=it[1]))(_item(g)),
    x=lambda p, full: p['n'] * p['c'] * (1 + (p['t'] / 100 if full else 0)), need=lambda x, p, full: x >= p['n'] * p['c'] * (1 + (p['t'] / 100 if full else 0)),
    text=lambda p: f"{p['who']} buys {p['n']} {p['item']} at {fmt(p['c'])} dollars each. A sales tax of {p['t']}% is added at the checkout. {p['who']} must be able to pay the full bill.", relation='',
    trace=lambda p: [1 + p['t'] / 100, p['n'] * p['c'] * p['t'] / 100, p['n'] * p['c'] * (1 + p['t'] / 100)])
add(name='paint_waste', group='far', domain='everyday', effect='paint lost in trays and rollers', unit='litres', ask='amount of paint to buy',
    sample=lambda g: dict(A=I(g, 12, 160), c=I(g, 1, 3), q=I(g, 7, 14), w=I(g, 8, 22)),
    x=lambda p, full: p['A'] * p['c'] / p['q'] / (1 - (p['w'] / 100 if full else 0)), need=lambda x, p, full: x * (1 - (p['w'] / 100 if full else 0)) * p['q'] >= p['A'] * p['c'],
    text=lambda p: f"A wall area of {p['A']} m² needs {p['c']} coat{'s' if p['c'] > 1 else ''} of paint. One litre of paint covers {p['q']} m² once. Of the paint that is bought, {p['w']}% is lost in trays and rollers and never reaches the wall. The whole job must be finished.", relation='',
    trace=lambda p: [1 - p['w'] / 100, p['q'] * (1 - p['w'] / 100), p['A'] * p['c'] / p['q'] / (1 - p['w'] / 100)])
def _trip(g):
    while True:
        p = dict(D=I(g, 12, 60) * 10, v=I(g, 60, 110), n=I(g, 1, 4), m=I(g, 2, 9) * 5); q = p['n'] * p['m'] / 60 / (p['D'] / p['v'])
        if .08 <= q <= .4: return p
add(name='trip_stops', group='far', domain='everyday', effect='rest stops', unit='hours', ask='total trip time',
    sample=_trip,
    x=lambda p, full: p['D'] / p['v'] + (p['n'] * p['m'] / 60 if full else 0), need=lambda x, p, full: x >= p['D'] / p['v'] + (p['n'] * p['m'] / 60 if full else 0),
    text=lambda p: f"A driver has {p['D']} km to cover at an average driving speed of {p['v']} km/h and will stop {p['n']} time{'s' if p['n'] > 1 else ''} for {p['m']} minutes{' each' if p['n'] > 1 else ''}. The driver must allow enough time to arrive.", relation='',
    trace=lambda p: [p['n'] * p['m'] / 60, p['n'] * p['m'], p['D'] / p['v'] + p['n'] * p['m'] / 60])
add(name='meat_shrinkage', group='far', domain='everyday', effect='weight lost in the oven', unit='kg', ask='amount of raw beef to buy',
    sample=lambda g: dict(n=I(g, 4, 60), q=I(g, 12, 30) * 10, s=I(g, 18, 35)),
    x=lambda p, full: p['n'] * p['q'] / 1e3 / (1 - (p['s'] / 100 if full else 0)), need=lambda x, p, full: x * (1 - (p['s'] / 100 if full else 0)) >= p['n'] * p['q'] / 1e3,
    text=lambda p: f"A cook wants to serve {p['n']} guests {p['q']} g of cooked beef each. Beef loses {p['s']}% of its raw weight in the oven. Every guest must get the full portion.", relation='',
    trace=lambda p: [1 - p['s'] / 100, p['n'] * p['q'] / 1e3 / (1 - p['s'] / 100), p['n'] * p['q'] / (1 - p['s'] / 100), p['q'] / (1 - p['s'] / 100)])
add(name='sprinkler_evaporation', group='far', domain='everyday', effect='water that evaporates', unit='litres', ask='amount of water to spray',
    sample=lambda g: dict(A=I(g, 20, 400), d=I(g, 5, 30), e=I(g, 10, 30)),
    x=lambda p, full: p['A'] * p['d'] / (1 - (p['e'] / 100 if full else 0)), need=lambda x, p, full: x * (1 - (p['e'] / 100 if full else 0)) >= p['A'] * p['d'],
    text=lambda p: f"A garden of {p['A']} m² needs {p['d']} mm of water in the soil (1 mm on 1 m² is 1 litre). Of the water the sprinkler puts out, {p['e']}% evaporates before it soaks in. The soil must get all the water it needs.", relation='',
    trace=lambda p: [1 - p['e'] / 100, p['A'] * p['d'] / (1 - p['e'] / 100)])
add(name='download_overhead', group='far', domain='everyday', effect='line capacity used by overhead', unit='seconds', ask='time to allow for the download',
    sample=lambda g: dict(S=U(g, .5, 40, 2), r=I(g, 4, 60) * 5, o=I(g, 8, 22)),
    x=lambda p, full: p['S'] * 8000 / (p['r'] * (1 - (p['o'] / 100 if full else 0))), need=lambda x, p, full: x * p['r'] * (1 - (p['o'] / 100 if full else 0)) >= p['S'] * 8000,
    text=lambda p: f"A file of {fmt(p['S'])} GB (1 GB = 8000 megabits) is downloaded over a line rated at {p['r']} megabits per second. Protocol overhead uses {p['o']}% of the line rate, so only the rest carries the file. The whole file must arrive.", relation='',
    trace=lambda p: [p['r'] * (1 - p['o'] / 100), 1 - p['o'] / 100, p['S'] * 8000 / (p['r'] * (1 - p['o'] / 100))])
add(name='coupon_discount', group='far', domain='everyday', effect='coupon discount', unit='dollars', ask='amount of money needed',
    sample=lambda g: (lambda it: dict(n=I(g, 2, 24), c=U(g, 3, 60), t=I(g, 8, 30), item=it[0], who=it[1]))(_item(g)),
    x=lambda p, full: p['n'] * p['c'] * (1 - (p['t'] / 100 if full else 0)), need=lambda x, p, full: x >= p['n'] * p['c'] * (1 - (p['t'] / 100 if full else 0)),
    text=lambda p: f"{p['who']} buys {p['n']} {p['item']} at {fmt(p['c'])} dollars each and has a coupon that takes {p['t']}% off the whole bill. {p['who']} must be able to pay the bill.", relation='',
    trace=lambda p: [1 - p['t'] / 100, p['n'] * p['c'] * p['t'] / 100, p['n'] * p['c'] * (1 - p['t'] / 100)])
add(name='rain_credit', group='far', domain='everyday', effect='rain that already falls', unit='cubic metres', ask='amount of irrigation water',
    sample=lambda g: (lambda N: dict(N=N, R=max(3, int(round(N * float(g.uniform(.1, .33))))), A=U(g, .5, 12, 2)))(I(g, 40, 140)),
    x=lambda p, full: (p['N'] - (p['R'] if full else 0)) * p['A'] * 10, need=lambda x, p, full: x / (p['A'] * 10) + (p['R'] if full else 0) >= p['N'],
    text=lambda p: f"A field of {fmt(p['A'])} hectares needs {p['N']} mm of water this month (1 mm on 1 hectare is 10 cubic metres). Rain will supply {p['R']} mm of it. The crop must get all the water it needs.", relation='',
    trace=lambda p: [p['N'] - p['R'], (p['N'] - p['R']) * p['A'] * 10])

GROUPS = {g: [n for n, f in FAMILIES.items() if f.group == g] for g in ('train', 'near', 'far')}
