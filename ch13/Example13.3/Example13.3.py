"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 13 Electrochemistry in Sub- and Supercritical Fluids
Example 13.3
Reversible and thermoneutral voltages in hot compressed water: A water electrolyser is fed with
water at its operating temperature and pressure. In this example, we calculate E_rev and E_tn
between 298 and 773 K at 0.1, 5, and 25 MPa, with the product gases released either at 0.1 MPa or at
the cell pressure.

No command-line arguments: edit the SETTINGS block below and run   python Example13.3.py
For the overall reaction  H2O (T, P)  ->  H2 (T, P_gas) + 1/2 O2 (T, P_gas)  the script evaluates
  Delta_H(T, P) = Delta_fH0 + [h_H2 - h_H2(ref)] + 1/2 [h_O2 - h_O2(ref)] - [h_w(T, P) - h_w(ref)]
Delta_S(T, P) = Delta_S0  + (same differences of the molar entropies) with the reference state
298.15 K, 0.1 MPa and liquid water (Delta_fH0 = 285.83 kJ/mol, Delta_S0 = 163.3 J/mol/K). Water, H2
and O2 are pure real fluids from CoolProp (IAPWS-95 for water). The products are either released at
0.1 MPa (P_gas = 0.1 MPa) or at the cell pressure (P_gas = P); the entropy of mixing of the two
gases is ignored.
  E_rev = Delta_G / (2F),   E_tn = Delta_H / (2F),   Delta_G = Delta_H - T Delta_S.
Produces Fig. 13.3 (figure13.3.pdf).   Requires: numpy, matplotlib, CoolProp.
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
P_LIST   = [0.1, 5.0, 25.0]      # cell (water) pressures [MPa]
T_RANGE  = (298.15, 773.15)      # temperature range [K]
N_T      = 500
DH0, DS0 = 285.83e3, 163.34      # standard enthalpy [J/mol] and entropy [J/mol/K] of H2O(l) -> H2 + 1/2 O2 at 298.15 K
T_PRINT  = [298.15, 373.15, 473.15, 533.15, 573.15, 623.15, 653.15, 673.15, 773.15]
SAVE_FIG = "figure13.3.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
F, Tr, Pr = 96485.33212, 298.15, 0.101325e6

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- hs: molar enthalpy [J/mol] and entropy [J/mol/K] relative to 298.15 K, 0.101325 MPa.
- voltages
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def hs(fluid, T, P):
    """molar enthalpy [J/mol] and entropy [J/mol/K] relative to 298.15 K, 0.101325 MPa."""
    M = PropsSI('M', fluid)
    h = PropsSI('H', 'T', T, 'P', P, fluid) - PropsSI('H', 'T', Tr, 'P', Pr, fluid)
    s = PropsSI('S', 'T', T, 'P', P, fluid) - PropsSI('S', 'T', Tr, 'P', Pr, fluid)
    return h*M, s*M

def voltages(T, P, Pgas):
    hw, sw = hs('Water', T, P)
    hh, sh = hs('Hydrogen', T, Pgas)
    ho, so = hs('Oxygen', T, Pgas)
    dH = DH0 + hh + 0.5*ho - hw
    dS = DS0 + sh + 0.5*so - sw
    dG = dH - T*dS
    return dG/(2*F), dH/(2*F), T*dS/(2*F)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

T = np.linspace(*T_RANGE, N_T)
res = {}
for P in P_LIST:
    for case, Pg in (('1bar', Pr), ('cell', P*1e6)):
        res[(P, case)] = np.array([voltages(t, P*1e6, Pg) for t in T])

print("E_rev, E_tn and T dS/2F [V]; products at 0.1 MPa (and E_rev with products at the cell pressure)")
for P in P_LIST:
    print(f"\nP = {P} MPa")
    print("   T [K]   E_rev   E_tn   T dS/2F   E_rev(products at P)   E_tn(products at P)")
    for t in T_PRINT:
        a = voltages(t, P*1e6, Pr)
        b = voltages(t, P*1e6, P*1e6)
        print(f"{t:8.2f} {a[0]:7.3f} {a[1]:6.3f} {a[2]:8.3f} {b[0]:14.3f} {b[1]:20.3f}")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7.5*cm))
cols = {0.1: 'tab:blue', 5.0: 'k', 25.0: 'tab:red'}
for P in P_LIST:
    lab = f'{P:g} MPa'
    axs[0].plot(T, res[(P, '1bar')][:, 0], color=cols[P], label=f'{lab}, products at 0.1 MPa')
    if P > 0.2:
        axs[0].plot(T, res[(P, 'cell')][:, 0], color=cols[P], ls='--', label=f'{lab}, products at {P:g} MPa')
    axs[1].plot(T, res[(P, '1bar')][:, 1], color=cols[P], label=lab)
axs[0].set_ylabel(r'reversible voltage $E_\mathrm{rev}$ (V)')
axs[1].set_ylabel(r'thermoneutral voltage $E_\mathrm{tn}$ (V)')
axs[1].axhline(DH0/(2*F), color='gray', lw=.5, ls=':')
for k, ax in enumerate(axs):
    ax.set_xlabel(r'$T$ (K)')
    ax.set_xlim(*T_RANGE)
    ax.legend(frameon=False, loc='lower left')
    ax.text(-0.15, 0.95, 'AB'[k], transform=ax.transAxes, fontweight='bold', fontsize=8)
axs[1].set_ylim(1.2, 1.52)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
