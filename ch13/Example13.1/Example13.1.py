"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 13 Electrochemistry in Sub- and Supercritical Fluids
Example 13.1
Ion association and the conductivity maximum of dilute NaCl: Along an isobar, the viscosity of water
decreases and the ions become more mobile, while the dielectric constant decreases and the ions
pair. In this example, we combine both effects in the simplest possible model and ask where the
specific conductance of dilute NaCl at 25 MPa passes through its maximum.

No command-line arguments: edit the SETTINGS block below and run   python Example13.1.py
Along an isobar the script evaluates
  (i)   density rho and viscosity eta of water from IAPWS-95 / IAPWS 2008 (CoolProp),
  (ii)  the static dielectric constant eps (IAPWS R8-97, Fernandez et al. 1997, package iapws),
(iii) the limiting molar conductivity of NaCl from Walden's rule, Lambda0(T) = Lambda0(298 K)
eta(298 K)/eta(T),
(iv)  the ion-pair association constant from the Fuoss equation, K_A = (4 pi N_A a^3 / 3) exp(l_B /
a),
        with the Bjerrum length l_B = e^2 / (4 pi eps0 eps kB T) and contact distance a,
(v)   the degree of dissociation alpha from K_A = (1 - alpha) / (alpha^2 c gamma^2), with the
extended Debye-Hueckel
        activity coefficient of the free ions, and the Onsager limiting-law correction of Lambda,
(vi)  the specific conductance kappa = alpha c Lambda(alpha c) for several molalities, with and
without association,
        plotted relative to its value at 298 K.
Produces Fig. 13.1 (figure13.1.pdf).   Requires: numpy, scipy, matplotlib, CoolProp, iapws.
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
P_MPA    = 25.0                       # pressure of the isobar [MPa]
T_RANGE  = (298.15, 700.0)            # temperature range [K]
N_T      = 300                        # number of temperatures
MOLALITY = [0.001, 0.01, 0.1]         # NaCl molalities [mol/kg]
LAMBDA0_298 = 126.4                   # limiting molar conductivity of NaCl at 298 K [S cm2 mol-1]
A_CONTACT   = 0.40                    # Na+...Cl- contact distance used in Fuoss and Debye-Hueckel equations [nm]
T_PRINT  = [298.15, 373.15, 473.15, 573.15, 623.15, 643.15, 653.15, 663.15]   # temperatures printed [K]
SAVE_FIG = "figure13.1.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
e, kB, NA, eps0 = 1.602176634e-19, 1.380649e-23, 6.02214076e23, 8.8541878128e-12

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- water
- solution: kappa [S/m], alpha, K_A [L/mol], Lambda0 [S cm2/mol] for NaCl at molality m.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def water(T, P):
    rho = PropsSI('D', 'T', T, 'P', P*1e6, 'Water')          # kg/m3
    eta = PropsSI('V', 'T', T, 'P', P*1e6, 'Water')          # Pa s
    return rho, eta, _Dielectric(rho, T)

def solution(m, T, P, assoc=True):
    """kappa [S/m], alpha, K_A [L/mol], Lambda0 [S cm2/mol] for NaCl at molality m."""
    rho, eta, eps = water(T, P)
    eta298 = PropsSI('V', 'T', 298.15, 'P', P*1e6, 'Water')
    L0 = LAMBDA0_298*eta298/eta                                # Walden's rule
    a = A_CONTACT*1e-9
    lB = e**2/(4*np.pi*eps0*eps*kB*T)                          # Bjerrum length [m]
    KA = 4*np.pi*NA*a**3/3*np.exp(lB/a)*1e3                    # [L/mol]
    c = m*rho/1e3                                              # mol/L (dilute: c = m rho)
    # Debye-Hueckel constants (molar ionic strength)
    kappa_D2 = 2*NA*1e3*e**2/(eps0*eps*kB*T)                   # Debye kappa^2 / I  [m^-2 per mol/L]
    def lng(I):
        k = np.sqrt(kappa_D2*I)
        return -lB*k/(2*(1 + k*a))
    if assoc:
        f = lambda al: (1 - al) - KA*al**2*c*np.exp(2*lng(al*c))
        alpha = brentq(f, 1e-12, 1.0)
    else:
        alpha = 1.0
    ci = alpha*c
    # Onsager limiting law, Lambda = Lambda0 - (B1 Lambda0 + B2) sqrt(ci) / (1 + kappa a); cgs constants
    B1 = 8.204e5/(eps*T)**1.5                                  # (L/mol)^1/2
    B2 = 82.50/((eta*10)*(eps*T)**0.5)                         # S cm2 mol-1 (L/mol)^1/2, eta in poise
    kap = np.sqrt(kappa_D2*ci)
    L = L0 - (B1*L0 + B2)*np.sqrt(ci)/(1 + kap*a)
    kappa = ci*1e3*L*1e-4                                      # mol/m3 * S m2/mol = S/m
    return kappa, alpha, KA, L0, rho, eta, eps

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

T = np.linspace(*T_RANGE, N_T)
res = {m: np.array([solution(m, t, P_MPA) for t in T]) for m in MOLALITY}
res0 = {m: np.array([solution(m, t, P_MPA, assoc=False) for t in T]) for m in MOLALITY}

print(f"P = {P_MPA} MPa, a = {A_CONTACT} nm, Lambda0(298 K) = {LAMBDA0_298} S cm2/mol")
print("   T [K]  rho [kg/m3]  eta [uPa s]   eps   Lambda0 [S cm2/mol]  log10 K_A [L/mol]  alpha(0.01 m)  kappa(0.01 m) [S/m]")
for t in T_PRINT:
    k, al, KA, L0, rho, eta, eps = solution(0.01, t, P_MPA)
    print(f"{t:8.2f} {rho:10.1f} {eta*1e6:11.1f} {eps:7.2f} {L0:14.0f} {np.log10(KA):16.2f} {al:14.3f} {k:14.4f}")
for m in MOLALITY:
    i = np.argmax(res[m][:, 0])
    j = np.argmax(res0[m][:, 0])
    print(f"m = {m:5.3f} mol/kg: kappa_max = {res[m][i,0]:.4f} S/m at {T[i]:.0f} K "
          f"(kappa at 298 K = {res[m][0,0]:.4f} S/m); without association the maximum is at {T[j]:.0f} K")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7.5*cm))
ax = axs[0]
ax.semilogy(T, res[0.01][:, 2], color='k', label=r'$K_\mathrm{A}$ (L mol$^{-1}$)')
ax.semilogy(T, res[0.01][:, 3], color='tab:blue', label=r'$\Lambda_0$ (S cm$^2$ mol$^{-1}$)')
ax.semilogy(T, res[0.01][:, 6], color='tab:red', label=r'$\varepsilon$')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(r'$K_\mathrm{A}$, $\Lambda_0$, $\varepsilon$')
ax.set_xlim(*T_RANGE)
ax.set_ylim(0.5, 1e6)
ax2 = ax.twinx()
for m, ls in zip(MOLALITY, [':', '--', '-.']):
    ax2.plot(T, res[m][:, 1], color='tab:gray', ls=ls, label=fr'$\alpha$, {m:g} mol kg$^{{-1}}$')
ax2.set_ylabel(r'degree of dissociation $\alpha$')
ax2.set_ylim(0, 1.05)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.62))
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = axs[1]
cols = ['tab:blue', 'k', 'tab:red']
for m, c in zip(MOLALITY, cols):
    ax.plot(T, res[m][:, 0]/res[m][0, 0], color=c, label=fr'{m:g} mol kg$^{{-1}}$')
    ax.plot(T, res0[m][:, 0]/res0[m][0, 0], color=c, ls=':', lw=.5)
ax.plot([], [], color='gray', ls=':', lw=.5, label=r'$\alpha=1$')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(r'$\kappa(T)\,/\,\kappa(298\ \mathrm{K})$')
ax.set_xlim(*T_RANGE)
ax.set_ylim(0, None)
ax.legend(frameon=False, loc='upper left')
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
