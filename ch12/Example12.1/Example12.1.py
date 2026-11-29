"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 12 Supercritical Water and Hydrothermal Processes
Example 12.1
Water across the pseudocritical line: The properties that control the chemistry of SCW change most
rapidly near the pseudocritical temperature. In this example, we evaluate them along four isobars
between 550 and 800 K and locate the pseudocritical temperature T_pc(P), taken as the maximum of
C_p at constant pressure.

No command-line arguments: edit the SETTINGS block below and run   python Example12.1.py
Along isobars above the critical pressure the script evaluates
  (i)   density rho and isobaric heat capacity Cp from IAPWS-95 (CoolProp),
(ii)  the static dielectric constant eps from the IAPWS formulation of Fernandez et al. (1997),
IAPWS R8-97,
(iii) the ionic product pKw = -log10(Kw / (mol/kg)^2) from the IAPWS formulation IAPWS R11-24
(Bandura-Lvov equation, 2024 parameters),
  (iv)  the pseudocritical temperature T_pc(P) (maximum of Cp) and the properties at T_pc,
(v)   the fraction of the Born solvation free energy of an ion, (1 - 1/eps), relative to ambient
water.
Produces Fig. 12.1 (figure12.1.pdf).   Requires: numpy, scipy, matplotlib, CoolProp, iapws.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from CoolProp.CoolProp import PropsSI
from iapws._iapws import _Dielectric, _Kw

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
PRESSURES  = [23, 25, 30, 40]             # isobars [MPa]
T_MIN, T_MAX, N_T = 550.0, 800.0, 1201    # temperature grid [K]
T_AMB, P_AMB = 298.15, 0.101325           # ambient reference state for the Born fraction [K, MPa]
PKW_CROSS  = 14.0                         # Antal's ionic/radical boundary, Kw = 1e-14 (drawn in panel D)
TABLE_T    = [573.15, 623.15, 650.0, 673.15, 700.0, 773.15]   # temperatures of the printed table at 25 MPa [K]
SAVE_FIG   = "figure12.1.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- dielectric: T [K], rho [kg/m3] -> relative permittivity of water.
- pKw: T [K], rho [kg/m3] -> pKw on the molal scale.
- props: P [MPa]
- T_pc: maximum of Cp on the isobar
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- IAPWS formulations from the open-source package "iapws" (pip install iapws):
#   _Dielectric(rho, T): static dielectric constant, IAPWS R8-97 (Fernandez et al., J. Phys. Chem. Ref. Data 26, 1125 (1997))
#   _Kw(rho, T):         pKw on the molal scale, IAPWS R11-24 (revised 2024 parameters of the Bandura-Lvov equation)
def dielectric(T, rho):
    """T [K], rho [kg/m3] -> relative permittivity of water."""
    return _Dielectric(rho, T)

def pKw(T, rho):
    """T [K], rho [kg/m3] -> pKw on the molal scale."""
    return _Kw(rho, T)

def props(T, P):                                                # P [MPa]
    rho = PropsSI('D', 'T', T, 'P', P*1e6, 'Water')
    cp = PropsSI('C', 'T', T, 'P', P*1e6, 'Water')/1e3
    return rho, cp, dielectric(T, rho), pKw(T, rho)

def T_pc(P):                                                    # maximum of Cp on the isobar
    res = minimize_scalar(lambda T: -PropsSI('C', 'T', T, 'P', P*1e6, 'Water'), bounds=(648.0, 760.0),
                          method='bounded', options={'xatol': 1e-3})
    return res.x

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- checks against the IAPWS check values / ambient water
rho_a = PropsSI('D', 'T', T_AMB, 'P', P_AMB*1e6, 'Water')
eps_a = dielectric(T_AMB, rho_a)
print(f"check: eps(298.15 K, 0.1 MPa) = {eps_a:.2f}  (78.41);  pKw(300 K, 1000 kg/m3) = {pKw(300.0, 1000.0):.6f}  (13.906672, IAPWS R11-24)")
born_a = 1 - 1/eps_a

T = np.linspace(T_MIN, T_MAX, N_T)
data = {P: np.array([props(t, P) for t in T]).T for P in PRESSURES}
pc = {}
print("\n P [MPa]  T_pc [K]  T_pc [C]  rho [kg/m3]  Cp,max [kJ/kg K]  eps   pKw")
for P in PRESSURES:
    t = T_pc(P)
    r, c, e, k = props(t, P)
    pc[P] = (t, r, c, e, k)
    print(f"{P:7.1f}  {t:8.1f}  {t-273.15:8.1f}  {r:10.0f}  {c:14.1f}  {e:6.2f}  {k:5.2f}")
P0 = 25
print(f"\n{P0} MPa:   T [K]   rho     Cp      eps    pKw    Born fraction (1-1/eps)/(1-1/eps_amb)")
for t in TABLE_T:
    r, c, e, k = props(t, P0)
    print(f"        {t:7.2f}  {r:6.1f}  {c:6.2f}  {e:6.2f}  {k:5.2f}   {(1-1/e)/born_a:5.3f}")

# ---------------- figure
cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(PRESSURES)))
fig, axs = plt.subplots(2, 2, figsize=(19*cm, 13.0*cm))
axs = axs.flatten()
lab = ['A', 'B', 'C', 'D']
ylab = [r'$\rho$ (kg m$^{-3}$)', r'$C_\mathrm{p}$ (kJ kg$^{-1}$ K$^{-1}$)', r'$\varepsilon$', r'p$K_\mathrm{w}$']
for j, ax in enumerate(axs):
    for P, c in zip(PRESSURES, cols):
        ax.plot(T, data[P][j], color=c, label=f'{P:d} MPa')
        ax.plot(pc[P][0], pc[P][1+j], 'o', mfc='white', mec=c, ms=3, mew=.6, zorder=5)
    ax.set_xlabel('$T$ (K)')
    ax.set_ylabel(ylab[j])
    ax.set_xlim(T_MIN, T_MAX)
    ax.text(-0.15, 0.95, lab[j], transform=ax.transAxes, 
            fontweight='bold', fontsize=8)
axs[1].set_yscale('log')
axs[1].set_ylim(3, 400)
axs[2].set_yscale('log')
axs[2].set_ylim(1, 40)
axs[3].axhline(PKW_CROSS, color='gray', ls='--', lw=.5)
axs[3].text(T_MIN + 5, PKW_CROSS + 0.2, r'$K_\mathrm{w}=10^{-14}$', color='gray', va='top', ha='left')
axs[3].invert_yaxis()
axs[0].legend(frameon=False, loc='upper right')
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("\nsaved", SAVE_FIG)
