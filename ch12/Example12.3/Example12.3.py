"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 12 Supercritical Water and Hydrothermal Processes
Example 12.3
The pseudocritical pinch of an SCWO recuperator: An SCWO reactor is operated adiabatically with an
outlet temperature of 873 K at 25 MPa, and the feed (298 K) is preheated in a counter-current
recuperator by the reactor effluent. In this example, we ask how far the feed can be preheated for a
given minimum approach temperature Delta T_min, and how much heat the oxidation must then release.

No command-line arguments: edit the SETTINGS block below and run   python Example12.3.py
The cold feed (water at P_FEED, T_IN) is preheated in a counter-current recuperator by the reactor
effluent (water at P_EFF, leaving an adiabatic reactor at T_OUT). Both streams are treated as pure
water (IAPWS-95 via CoolProp) with equal mass flow, i.e. the feed is dilute and the oxidant and
gaseous products are neglected. For a given minimum approach temperature dT_min the script finds the
largest recuperated duty Q, so that min[T_hot(q) - T_cold(q)] = dT_min along the exchanger, and
  T_pre  = preheat temperature of the feed leaving the recuperator,
q_rxn  = h(T_OUT) - h(T_pre) = heat that the oxidation must release per kg of feed (autothermal
operation),
COD    = q_rxn / Q_O2, the chemical oxygen demand that releases q_rxn (Q_O2 = heat released per kg
O2 consumed). A fluid with the same mean heat capacity but no pseudocritical peak is shown for
comparison (q_rxn = cp_mean * dT_min). Panel A: temperature vs recuperated duty for dT_min = DT_A.  
Panel B: q_rxn and COD vs dT_min.
Produces Fig. 12.3 (figure12.3.pdf).   Requires: numpy, scipy, matplotlib, CoolProp.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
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
P_LIST  = [25.0, 30.0]          # pressures of both streams [MPa] (one curve per pressure in panel B)
T_IN    = 298.15                # feed temperature [K]
T_OUT   = 873.15                # reactor outlet temperature [K]
DT_A    = 20.0                  # minimum approach temperature of panel A [K]
DT_LIST = np.linspace(5.0, 60.0, 23)   # minimum approach temperatures of panel B [K]
Q_O2    = 13.6                  # heat released per g of O2 consumed [kJ/g] (Thornton's rule, organic compounds)
N_GRID  = 2000                  # points along the exchanger
SAVE_FIG = "figure12.3.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- h
- T_of_h: inverse of h(T) on the isobar, by interpolation in a fine table (0.02 K steps).
- profiles: temperatures of the cold and hot streams vs recuperated duty q (0 = cold end) for duty Q
[kJ/kg].
- design
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def h(T, P):
    return PropsSI('H', 'T', T, 'P', P*1e6, 'Water')/1e3          # kJ/kg
_TAB = {}
def T_of_h(hh, P):
    """inverse of h(T) on the isobar, by interpolation in a fine table (0.02 K steps)."""
    if P not in _TAB:
        TT = np.arange(T_IN - 5.0, T_OUT + 5.0, 0.02)
        _TAB[P] = (PropsSI('H', 'T', TT, 'P', P*1e6, 'Water')/1e3, TT)
    return np.interp(hh, *_TAB[P])

def profiles(Q, P):
    """temperatures of the cold and hot streams vs recuperated duty q (0 = cold end) for duty Q [kJ/kg]."""
    q = np.linspace(0.0, Q, N_GRID)
    Tc = T_of_h(h(T_IN, P) + q, P)                 # cold stream heated from T_IN
    Th = T_of_h(h(T_OUT, P) - Q + q, P)            # hot stream, enters at the hot end (q = Q) at T_OUT
    return q, Tc, Th

def design(dTmin, P):
    hin, hout = h(T_IN, P), h(T_OUT, P)
    def f(Q):
        q, Tc, Th = profiles(Q, P)
        return np.min(Th - Tc) - dTmin             # min(Th - Tc) - dT_min
    Q = brentq(f, 1.0, hout - hin - 1e-3, xtol=1e-3)
    q, Tc, Th = profiles(Q, P)
    i = np.argmin(Th - Tc)
    return dict(Q=Q, T_pre=Tc[-1], q_rxn=hout - h(Tc[-1], P), T_pinch_cold=Tc[i], T_pinch_hot=Th[i], q=q, Tc=Tc, Th=Th)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

print(f"T_IN = {T_IN} K, T_OUT = {T_OUT} K, Q_O2 = {Q_O2} kJ/g O2")
res = {}
for P in P_LIST:
    cpm = (h(T_OUT, P) - h(T_IN, P))/(T_OUT - T_IN)
    res[P] = [design(dt, P) for dt in DT_LIST]
    print(f"\nP = {P} MPa: mean cp = {cpm:.2f} kJ/kg K")
    print(" dT_min  Q [kJ/kg]  T_pre [K]  pinch (cold/hot) [K]  q_rxn [kJ/kg]  COD [g/kg]  q_rxn(no peak) [kJ/kg]")
    for dt, d in zip(DT_LIST, res[P]):
        if abs(dt - round(dt/5)*5) < 1e-6 and int(round(dt)) in (5, 10, 20, 30, 40, 60):
            print(f"{dt:6.0f}  {d['Q']:9.0f}  {d['T_pre']:9.1f}  {d['T_pinch_cold']:7.1f}/{d['T_pinch_hot']:6.1f}"
                  f"  {d['q_rxn']:12.0f}  {d['q_rxn']/Q_O2:9.0f}  {cpm*dt:12.0f}")

# ---------------- figure
P0 = P_LIST[0]
d = design(DT_A, P0)
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 8*cm))
ax = axs[0]
ax.plot(d['q'], d['Th'], color='tab:red', label=f'effluent ({P0:.0f} MPa)')
ax.plot(d['q'], d['Tc'], color='tab:blue', label=f'feed ({P0:.0f} MPa)')
i = np.argmin(d['Th'] - d['Tc'])
ax.plot([d['q'][i]]*2, [d['Tc'][i], d['Th'][i]], color='k', lw=.5)                     # pinch: vertical segment
ax.plot([d['q'][i]]*2, [d['Tc'][i], d['Th'][i]], 'o', mfc='white', mec='k', ms=2.5, mew=.5)
ax.text(d['q'][i], d['Tc'][i] - 20, f'Pinch, $\\Delta T$ = {DT_A:.0f} K', va='top',
        fontsize=7)
ax.axhline(d['T_pre'], color='k', lw=.5, ls='--')
ax.text(30, d['T_pre'] + 10, f"$T_\\mathrm{{pre}}$ = {d['T_pre']:.0f} K", color='k')
ax.set_xlabel(r'recuperated duty $q$ (kJ kg$^{-1}$)')
ax.set_ylabel(r'$T$ (K)')
ax.set_ylim(280, 900)
hs = ax.get_legend_handles_labels()
ax.legend(*hs, frameon=False, loc='lower right')
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax.set_xlim([0,2750])
ax.set_ylim([300,900])
ax = axs[1]
for P, c in zip(P_LIST, ['k', 'tab:gray']):
    cpm = (h(T_OUT, P) - h(T_IN, P))/(T_OUT - T_IN)
    ax.plot(DT_LIST, [x['q_rxn'] for x in res[P]], color=c, label=f'water, {P:.0f} MPa')
    ax.plot(DT_LIST, cpm*DT_LIST, color=c, ls=':', label=f'no peak, {P:.0f} MPa')
ax.set_xlabel(r'Minimum approach $\Delta T_\mathrm{min}$ (K)')
ax.set_ylabel(r'$q_\mathrm{rxn}$ (kJ kg$^{-1}$)')
ax.set_xlim(DT_LIST[0], DT_LIST[-1])
ax.set_ylim(0, None)
sec = ax.secondary_yaxis('right', functions=(lambda x: x/Q_O2, lambda y: y*Q_O2))
sec.set_ylabel(r'COD (g O$_2$ kg$^{-1}$)')
ax.legend(frameon=False, loc='upper left')
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
