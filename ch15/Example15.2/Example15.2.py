"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 15 Regulatory, Safety, and Hazard Mitigation in Supercritical Fluid Processes
Example 15.2
Adiabatic temperature rise and feed upsets in an SCWO reactor: An aqueous isopropanol solution is
oxidized in an adiabatic tubular reactor at 25 MPa. In this example, we ask how the outlet
temperature depends on the feed concentration and the inlet temperature, and how large a temperature
excursion a step increase of 0.5 wt% in isopropanol causes.

No command-line arguments: edit the SETTINGS block below and run   python Example15.2.py
The reactor is adiabatic and the feed is a dilute aqueous solution of an organic compound
(isopropanol).  The heat released per kg of feed is q = w * COD_spec * 13.6 kJ/g O2 (Thornton's
rule, as in Example 12.3); the reacting mixture is treated as pure water (IAPWS-95 via CoolProp), so
that the outlet temperature follows from
        h_w(T_out, P) = h_w(T_in, P) + q. The script evaluates
  (i)   T_out versus feed concentration w for several reactor inlet temperatures (panel A),
(ii)  the temperature excursion caused by a step increase dw in the organic concentration, versus
the normal outlet
        temperature, at two pressures (panel B),
(iii) the feed concentration needed to reach a target outlet temperature from a given inlet
temperature.
Produces Fig. 15.2 (figure15.2.pdf).   Requires: numpy, scipy, matplotlib, CoolProp.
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
P_REACT   = 25.0                          # reactor pressure for panel A [MPa]
T_IN      = [573.15, 623.15, 653.15, 673.15]   # reactor inlet temperatures for panel A [K]
W_GRID    = np.linspace(0.0, 5.0, 101)    # isopropanol mass fraction [wt%]
P_UPSET   = [25.0, 30.0]                  # pressures for panel B [MPa]
DW_UPSET  = 0.5                           # step increase in isopropanol concentration [wt%]
T_OUT_GRID= np.linspace(640.0, 950.0, 125)# normal outlet temperatures for panel B [K]
T_TARGET  = 873.15                        # target outlet temperature for the autothermal question [K]
T_MAX_DES = 923.15                        # design maximum temperature of the reactor wall [K]
THORNTON  = 13.6                          # kJ per g O2 consumed
COD_IPA   = 4.5*31.998/60.096             # g O2 per g isopropanol (C3H8O + 4.5 O2 -> 3 CO2 + 4 H2O)
SAVE_FIG  = "figure15.2.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
q_per_wt = 10.0*COD_IPA*THORNTON          # kJ per kg feed per wt% isopropanol (1 wt% = 10 g/kg)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- h
- T_of_h
- T_out
- w_needed
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def h(T, P):
    return PropsSI('H','T',T,'P',P*1e6,'Water')/1e3              # kJ/kg
def T_of_h(hh, P):
    return PropsSI('T','H',hh*1e3,'P',P*1e6,'Water')

def T_out(T_in, w, P):
    return T_of_h(h(T_in, P) + w*q_per_wt, P)

def w_needed(T_in, T_target, P):
    return (h(T_target, P) - h(T_in, P))/q_per_wt

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

print(f"Isopropanol: COD = {COD_IPA:.3f} g O2/g, heat release = {COD_IPA*THORNTON:.1f} kJ/g -> {q_per_wt:.0f} kJ/kg feed per wt%")
print(f"\nP = {P_REACT} MPa: T_in [K]   T_out at 1, 2, 3 wt% [K]      w needed for T_out = {T_TARGET:.0f} K [wt%]")
for Ti in T_IN:
    to = [T_out(Ti, w, P_REACT) for w in (1, 2, 3)]
    print(f"            {Ti:7.2f}   {to[0]:7.1f} {to[1]:7.1f} {to[2]:7.1f}        {w_needed(Ti, T_TARGET, P_REACT):5.2f}")
print(f"\nExcursion for a +{DW_UPSET} wt% step:  P [MPa]   T_out,0 [K]  ->  dT [K]   (mean cp over the step [kJ/kg/K])")
for P in P_UPSET:
    for To in (650.0, 660.0, 700.0, 773.15, 873.15):
        T1 = T_of_h(h(To, P) + DW_UPSET*q_per_wt, P)
        print(f"                                   {P:5.1f}   {To:7.1f}   ->  {T1-To:6.1f}   ({DW_UPSET*q_per_wt/(T1-To):5.2f})")
    To_lim = brentq(lambda To: T_of_h(h(To, P) + DW_UPSET*q_per_wt, P) - T_MAX_DES, 600.0, T_MAX_DES)
    print(f"   highest normal T_out that keeps the upset below {T_MAX_DES:.0f} K at {P} MPa: {To_lim:.1f} K")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 6.5*cm))
cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(T_IN)))
for Ti, c in zip(T_IN, cols):
    axs[0].plot(W_GRID, [T_out(Ti, w, P_REACT) for w in W_GRID], color=c, label=f'$T_\\mathrm{{in}}$ = {Ti:.0f} K')
Tpc = 658.0
axs[0].axhline(Tpc, color='gray', ls='--', lw=.5)
axs[0].text(W_GRID[-1], Tpc+4, r'$T_\mathrm{pc}$', color='gray', ha='right', va='bottom')
axs[0].set_xlabel('Isopropanol in feed (wt%)')
axs[0].set_ylabel(r'$T_\mathrm{out}$ (K)')
axs[0].set_xlim(W_GRID[0], W_GRID[-1])
axs[0].legend(frameon=False, loc='upper left')
cols2 = plt.cm.viridis(np.linspace(0.0, 0.6, len(P_UPSET)))
for P, c in zip(P_UPSET, cols2):
    dT = [T_of_h(h(To, P) + DW_UPSET*q_per_wt, P) - To for To in T_OUT_GRID]
    axs[1].plot(T_OUT_GRID, dT, color=c, label=f'{P:.0f} MPa')
axs[1].set_xlabel(r'Normal outlet temperature $T_\mathrm{out,0}$ (K)')
axs[1].set_ylabel(f'Excursion for +{DW_UPSET} wt% (K)')
axs[1].set_xlim(T_OUT_GRID[0], T_OUT_GRID[-1])
axs[1].set_ylim(0, None)
axs[1].legend(frameon=False, loc='lower right')
for ax, l in zip(axs, 'AB'):
    ax.text(-0.15, 0.95, l, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("\nsaved", SAVE_FIG)
