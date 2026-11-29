"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 12 Supercritical Water and Hydrothermal Processes
Example 12.2
Born solvation and the pressure sensitivity of ion association: The Born term of Eq. 12.4 also gives
the solvation free energy and the solvation volume of an ion, G_s=omega(1/varepsilon-1) and V_s=(d
G_s/d P)_T=-omega Q with Q=(1/varepsilon)(d/d P)_T. In this example, we evaluate both for the pair
Na+ + Cl- and use the volume to estimate how strongly pressure shifts the association Na+ + Cl-
leftharpoons NaCl(aq) near the pseudocritical line.

No command-line arguments: edit the SETTINGS block below and run   python Example12.2.py
With the Born term of the revised HKF model (constant Born coefficients omega, Sec. 12.2.4), the
solvation free energy and the solvation volume of the ion pair Na+ + Cl- (sum over the two ions) are
G_s = omega (1/eps - 1) ,        V_s = (dG_s/dP)_T = -omega Q ,     Q = (1/eps) (d ln eps / dP)_T .
If the neutral ion pair NaCl(aq) is assigned omega = 0, -V_s is the Born contribution to the volume
change of the association Na+ + Cl- -> NaCl(aq), and the pressure derivative of the association
constant follows from Eq. 7.4 (Chapter 7) applied to an equilibrium constant:   d log10 K_A / dP = -dV_A /
(RT ln 10) ,   dV_A = omega Q . eps(T, rho) is the IAPWS R8-97 formulation (Fernandez et al. 1997,
from the package iapws), rho from IAPWS-95 via CoolProp; (d eps/dP)_T by central differences. Panel
A: G_s vs T along isobars.   Panel B: Born volume of association dV_A vs T.
Produces Fig. 12.2 (figure12.2.pdf).   Requires: numpy, matplotlib, CoolProp, iapws.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI
from iapws._iapws import _Dielectric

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
OMEGA_CAL  = {"Na+": 0.3306e5, "Cl-": 1.4560e5}   # Born coefficients of the revised HKF model [cal/mol] (Shock and Helgeson 1988)
PRESSURES  = [25, 30, 40]                        # isobars [MPa]
T_MIN, T_MAX, N_T = 300.0, 800.0, 1001           # temperature grid [K]
DP         = 0.01                                # step of the pressure derivative [MPa]
TABLE_T    = [298.15, 573.15, 623.15, 650.0, 673.15, 773.15]  # temperatures of the printed table at 25 MPa [K]
SAVE_FIG   = "figure12.2.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
R = 8.314462618
OMEGA = sum(OMEGA_CAL.values())*4.184           # J/mol, Na+ + Cl-

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- dielectric
- eps_TP: P [MPa]
- born
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- IAPWS R8-97 static dielectric constant, from the open-source package "iapws" (pip install iapws)
def dielectric(T, rho):
    return _Dielectric(rho, T)

def eps_TP(T, P):                               # P [MPa]
    return dielectric(T, PropsSI('D', 'T', T, 'P', P*1e6, 'Water'))

def born(T, P):
    e = eps_TP(T, P)
    dedP = (eps_TP(T, P + DP) - eps_TP(T, P - DP))/(2*DP*1e6)          # 1/Pa
    Q = dedP/e**2                                                      # (1/eps) dln eps/dP
    Gs = OMEGA*(1/e - 1)/1e3                                           # kJ/mol
    dVA = OMEGA*Q*1e6                                                  # cm3/mol (association, Born part)
    dlogK = -dVA*1e-6*1e6/(R*T*np.log(10))                             # d log10 K_A / dP per MPa
    return e, Gs, dVA, dlogK

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

print(f"omega(Na+ + Cl-) = {OMEGA/1e3:.1f} kJ/mol")
print(f"check 298.15 K, 0.1 MPa: Q = {born(298.15, 0.1)[2]/OMEGA/1e6*1e5:.3e} 1/bar (5.90e-7 in SUPCRT92)")
print("\n25 MPa:  T [K]   eps    G_s [kJ/mol]   dV_A [cm3/mol]   dlog10 K_A/dP [1/MPa]")
for T in TABLE_T:
    e, Gs, dV, dl = born(T, 25)
    print(f"       {T:7.2f}  {e:6.2f}   {Gs:9.0f}   {dV:12.0f}   {dl:10.3f}")
for P in PRESSURES:
    TT = np.linspace(640, 760, 2401)
    dv = np.array([born(t, P)[2] for t in TT])
    i = np.argmax(dv)
    print(f"{P} MPa: largest dV_A = {dv[i]:.0f} cm3/mol at T = {TT[i]:.1f} K, dlog10 K_A/dP = {born(TT[i], P)[3]:.2f} per MPa")

T = np.linspace(T_MIN, T_MAX, N_T)
cols = plt.cm.viridis(np.linspace(0.15, 0.85, len(PRESSURES)))
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7.5*cm))
for P, c in zip(PRESSURES, cols):
    out = np.array([born(t, P) for t in T]).T
    axs[0].plot(T, out[1], color=c, label=f'{P:d} MPa')
    axs[1].plot(T, out[2], color=c, label=f'{P:d} MPa')
axs[0].axhline(OMEGA*(1/78.41 - 1)/1e3, color='gray', ls='--', lw=.5)
axs[0].text(0.95, 0.1, 'Ambient water', 
            color='k', transform=axs[0].transAxes, horizontalalignment='right',
            fontsize=6)
axs[0].set_ylabel(r'$G_\mathrm{s}$ of Na$^+$ + Cl$^-$ (kJ mol$^{-1}$)')
axs[0].set_xlim([500,800])
axs[1].set_xlim([500,800])
axs[1].set_ylabel(r'$\Delta V_\mathrm{A}$ (Born) (cm$^3$ mol$^{-1}$)')
axs[1].set_ylim(1, 1e5)
axs[1].minorticks_off()
for ax, l in zip(axs, 'AB'):
    ax.set_xlabel('$T$ (K)')
    #ax.set_xlim(T_MIN, T_MAX)
axs[0].text(-0.175, 0.95, "A", transform=axs[0].transAxes, 
        fontweight='bold', fontsize=8)
axs[1].text(-0.2, 0.95, "B", transform=axs[1].transAxes, 
            fontweight='bold', fontsize=8)
axs[0].legend(frameon=False, loc='upper left')
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
