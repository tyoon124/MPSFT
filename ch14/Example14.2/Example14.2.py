"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 14 Process Integration, Economic Metrics, and Sustainability Footprints
Example 14.2
Heat integration and exergy destruction in the solvent loop: For the two cycles of Example 14.1 at
an extraction pressure of 30 MPa, we calculate the minimum utilities for Delta T_min=10 K and the
exergy destruction in each unit.

No command-line arguments: edit the SETTINGS block below and run   python Example14.2.py
For the pump cycle and the compressor cycle at P_EXT, the process streams per kg of circulated CO2
are
pump cycle      : hot  : separator gas (P_SEP, T_SEP) -> subcooled liquid (P_SEP, T_SUB)       
(condenser)
cold : pump outlet (P_EXT) -> T_EXT                                            (heater)
valve outlet (P_SEP, two-phase) -> T_SEP                                (separator heater)
compressor cycle: hot  : compressor outlet (P_EXT) -> T_EXT                                     
(cooler)
cold : valve outlet (P_SEP, two-phase) -> T_SEP                                (separator heater)
The problem-table algorithm (shifted temperatures, heat cascade) gives the minimum hot and cold
utilities for DT_MIN. Exergy destruction (dead state T0): machines and valve T0*ds; heat exchange
with a utility at constant T_u: T0*(ds - q/T_u), with q the heat received by the stream. Hot utility
at T_HU, chilled brine at T_CHILL for the pump-cycle condenser, cooling water at T0 for the
compressor-cycle cooler. Without heat integration all heat goes to/from utilities. Printed: minimum
utilities (problem table). Figure: exergy destruction by unit (no heat integration).
Produces Fig. 14.2 (figure14.2.pdf).   Requires: numpy, matplotlib, CoolProp.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI

font = {'family':'Dejavu Sans','weight':'normal','size':6}
mpl.rc('font',**font)
for ax_ in ('xtick','ytick'):
    mpl.rcParams[ax_+'.major.size'] = 3
    mpl.rcParams[ax_+'.minor.size'] = 3
    mpl.rcParams[ax_+'.major.width'] = .5
    mpl.rcParams[ax_+'.minor.width'] = .5
mpl.rcParams['lines.linewidth']=.75
mpl.rcParams['axes.linewidth']=.5

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
2. Settings
Edit the parameters below to change the calculation.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ============================== SETTINGS ====================================
P_SEP   = 5.0                   # separator pressure [MPa]
T_SEP   = 318.15                # separator temperature [K]
T_EXT   = 313.15                # extractor temperature [K]
T_SUB   = 278.15                # pump inlet temperature [K]
P_EXT   = 30.0                  # extraction pressure [MPa]
ETA_P   = 0.75                  # pump isentropic efficiency [-]
ETA_C   = 0.75                  # compressor isentropic efficiency [-]
DT_MIN  = 10.0                  # minimum approach temperature [K]
T0      = 298.15                # dead-state temperature [K]
T_HU    = 353.15                # hot utility (hot water) temperature [K]
T_CHILL = 268.15                # chilled brine temperature for the pump-cycle condenser [K]
SAVE_FIG = "figure14.2.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
F = 'CO2'

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- hTP
- sTP
- hPS
- sPH
- TPH
- stream: path of an isobaric stream between enthalpies h_a and h_b: arrays (T, h) sorted by
increasing h.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
def hTP(T, P):
    return PropsSI('H', 'T', T, 'P', P*1e6, F)/1e3
def sTP(T, P):
    return PropsSI('S', 'T', T, 'P', P*1e6, F)/1e3
def hPS(P, s):
    return PropsSI('H', 'P', P*1e6, 'S', s*1e3, F)/1e3
def sPH(P, h):
    return PropsSI('S', 'P', P*1e6, 'H', h*1e3, F)/1e3
def TPH(P, h):
    return PropsSI('T', 'P', P*1e6, 'H', h*1e3, F)

def stream(P, h_a, h_b, n=400):
    """path of an isobaric stream between enthalpies h_a and h_b: arrays (T, h) sorted by increasing h."""
    hh = np.linspace(min(h_a, h_b), max(h_a, h_b), n)
    TT = np.array([TPH(P, x) for x in hh])
    TT = TT + 1e-7*np.arange(n)                     # makes T strictly increasing on the two-phase plateau
    return TT, hh

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Set constants and grids
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- states
h1 = hTP(T_SEP, P_SEP)
s1 = sTP(T_SEP, P_SEP)
hP2 = hTP(T_SUB, P_SEP)
sP2 = sTP(T_SUB, P_SEP)
hP3 = hP2 + (hPS(P_EXT, sP2) - hP2)/ETA_P
sP3 = sPH(P_EXT, hP3)
h4 = hTP(T_EXT, P_EXT)
s4 = sTP(T_EXT, P_EXT)
h5 = h4
s5 = sPH(P_SEP, h5)                                     # after the valve (both cycles)
hC2 = h1 + (hPS(P_EXT, s1) - h1)/ETA_C
sC2 = sPH(P_EXT, hC2)

cycles = {
 'pump':       dict(hot=[stream(P_SEP, hP2, h1)], cold=[stream(P_EXT, hP3, h4), stream(P_SEP, h5, h1)]),
 'compressor': dict(hot=[stream(P_EXT, h4, hC2)], cold=[stream(P_SEP, h5, h1)])}

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Define functions
- problem_table: minimum hot and cold utilities and the composite curves, by the heat cascade on
shifted temperatures.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def problem_table(hot, cold, dT):
    """minimum hot and cold utilities and the composite curves, by the heat cascade on shifted temperatures."""
    Ts = np.linspace(250, 560, 3101)                       # shifted-temperature grid (0.1 K)
    Ts = np.sort(Ts)[::-1]
    def H(T, h, Tq):
        return np.interp(Tq, T, h)
    surplus = []
    for Ta, Tb in zip(Ts[:-1], Ts[1:]):                      # Ta > Tb
        qh = sum(H(T, h, Ta + dT/2) - H(T, h, Tb + dT/2) for T, h in hot)
        qc = sum(H(T, h, Ta - dT/2) - H(T, h, Tb - dT/2) for T, h in cold)
        surplus.append(qh - qc)
    casc = np.r_[0, np.cumsum(surplus)]
    QH = max(0.0, -casc.min())
    QC = casc[-1] + QH
    Tg = np.linspace(250, 560, 3101)
    comp = lambda S: np.array([sum(H(T, h, x) - h[0] for T, h in S) for x in Tg])
    return QH, QC, Tg, comp(hot), comp(cold)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
6. Calculate the results
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

res = {}
for name, c in cycles.items():
    QH, QC, Tg, Hh, Hc = problem_table(c['hot'], c['cold'], DT_MIN)
    res[name] = (QH, QC, Tg, Hh, Hc)
    Qhot = Hh[-1]
    Qcold = Hc[-1]
    print(f"{name:10s}: total heating {Qcold:6.1f}, total cooling {Qhot:6.1f}, "
          f"Q_H,min = {QH:6.1f}, Q_C,min = {QC:6.1f}, recovered = {Qcold - QH:6.1f} kJ/kg  (DT_min = {DT_MIN} K)")

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
7. Define functions
- hx
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- exergy destruction without heat integration [kJ/kg]
def hx(s_in, s_out, q, Tu):
    return T0*((s_out - s_in) - q/Tu)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
8. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
ex = {'pump': {'pump/compressor': T0*(sP3 - sP2),
               'heater/cooler':   hx(sP3, s4, h4 - hP3, T_HU),
               'valve':           T0*(s5 - s4),
               'separator heater':hx(s5, s1, h1 - h5, T_HU),
               'condenser':       hx(s1, sP2, hP2 - h1, T_CHILL)},
      'compressor': {'pump/compressor': T0*(sC2 - s1),
               'heater/cooler':   hx(sC2, s4, h4 - hC2, T0),
               'valve':           T0*(s5 - s4),
               'separator heater':hx(s5, s1, h1 - h5, T_HU),
               'condenser':       0.0}}
w = {'pump': hP3 - hP2, 'compressor': hC2 - h1}
exin = {'pump': w['pump'] + (h4 - hP3 + h1 - h5)*(1 - T0/T_HU) + (h1 - hP2)*(T0/T_CHILL - 1),
        'compressor': w['compressor'] + (h1 - h5)*(1 - T0/T_HU)}
for name in ex:
    tot = sum(ex[name].values())
    print(f"\n{name} cycle, P_EXT = {P_EXT} MPa: shaft work {w[name]:.1f} kJ/kg, exergy supplied {exin[name]:.1f} kJ/kg, "
          f"destroyed {tot:.1f} kJ/kg")
    for k, v in ex[name].items():
        print(f"   {k:17s} {v:6.1f} kJ/kg  ({100*v/tot:4.1f} %)")

# ---------------- figure (exergy destruction by unit; the pinch results are printed above)
fig, ax = plt.subplots(figsize=(9.5*cm, 7*cm))
keys = list(ex['pump'].keys())
x = np.arange(len(keys))
ax.bar(x - 0.2, [ex['pump'][k] for k in keys], 0.4, color='tab:blue', label='pump cycle')
ax.bar(x + 0.2, [ex['compressor'][k] for k in keys], 0.4, color='tab:red', label='compressor cycle')
ax.set_xticks(x)
ax.set_xticklabels(keys, rotation=30, ha='right')
ax.set_ylabel(r'exergy destruction (kJ kg$^{-1}$)')
ax.legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
