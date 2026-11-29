"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 13 Electrochemistry in Sub- and Supercritical Fluids
Example 13.5
Surface reaction versus product-layer diffusion in hot leaching: LiCoO2 particles are leached in 1
mol L^-1 H2SO4 (with a reductant in excess) in liquid water at 5 MPa. In this example, we ask how
the time to 95% conversion and the controlling mechanism change between 298 and 523 K, for particle
radii of 2.5, 5, and 10 mum.

No command-line arguments: edit the SETTINGS block below and run   python Example13.5.py
For a spherical particle (radius r0, molar density rho_B) reacting with a leachant of concentration
c_A (stoichiometric factor b = mol solid per mol leachant) the shrinking-core model gives
(Levenspiel)
surface-reaction control:        t/tau_s = 1 - (1-X)^(1/3),                    tau_s = rho_B r0   /
(b k_s c_A)
product-layer diffusion control:  t/tau_D = 1 - 3(1-X)^(2/3) + 2(1-X),          tau_D = rho_B r0^2 /
(6 b D_e c_A)
mixed control (resistances in series):  t = tau_s g_s(X) + tau_D g_D(X). The surface rate constant
follows an Arrhenius law, k_s = k_s,ref exp[-E_a/R (1/T - 1/T_ref)], and the effective diffusivity
of the leachant in the liquid-filled porous product layer follows Stokes-Einstein, D_e ~ T/eta(T),
with the viscosity of liquid water at P_MPA (IAPWS via CoolProp). The film resistance is neglected.
Produces Fig. 13.5 (figure13.5.pdf).   Requires: numpy, matplotlib, CoolProp.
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
P_MPA   = 5.0                    # pressure, keeps water liquid up to 537 K [MPa]
RHO_B   = 5.05e6/97.87           # molar density of LiCoO2 [mol/m3] (5.05 g/cm3, 97.87 g/mol)
B_STOIC = 2/3                    # mol LiCoO2 per mol H2SO4 (2 LiCoO2 + 3 H2SO4 -> ...)
C_A     = 1000.0                 # leachant concentration [mol/m3] (1 mol/L)
R0_LIST = [2.5e-6, 5e-6, 10e-6]  # particle radii [m]
EA      = 50e3                   # apparent activation energy of the surface reaction [J/mol]
T_REF   = 343.15                 # reference temperature [K]
KS_REF  = 1.0e-7                 # surface rate constant at T_REF [m/s]
DE_298  = 1.0e-13                # effective diffusivity in the product layer at 298 K [m2/s]
T_CURVE = [298.15, 343.15, 373.15, 473.15]        # temperatures of panel A [K]
R0_A    = 5e-6                   # particle radius of panel A [m]
X_TARGET = 0.95                  # conversion for the time t_X of panel B
T_RANGE = (298.15, 523.15)
SAVE_FIG = "figure13.5.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
R = 8.314462618
eta298 = PropsSI('V', 'T', 298.15, 'P', P_MPA*1e6, 'Water')

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- ks
- De
- tau_s
- tau_D
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def ks(T):
    return KS_REF*np.exp(-EA/R*(1/T - 1/T_REF))
def De(T):
    return DE_298*(T/PropsSI('V', 'T', T, 'P', P_MPA*1e6, 'Water'))/(298.15/eta298)
def tau_s(T, r0):
    return RHO_B*r0/(B_STOIC*ks(T)*C_A)
def tau_D(T, r0):
    return RHO_B*r0**2/(6*B_STOIC*De(T)*C_A)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
gs = lambda X: 1 - (1 - X)**(1/3)
gD = lambda X: 1 - 3*(1 - X)**(2/3) + 2*(1 - X)

print(f"P = {P_MPA} MPa, E_a = {EA/1e3:.0f} kJ/mol, k_s({T_REF:.0f} K) = {KS_REF:.1e} m/s, D_e(298 K) = {DE_298:.1e} m2/s")
print(f"time to X = {X_TARGET}: surface-reaction, diffusion and mixed control [min]")
print("   T [K]   r0 [um]   tau_s [min]  tau_D [min]   t_s   t_D   t_mixed   share of diffusion")
for T in [298.15, 343.15, 373.15, 423.15, 473.15, 523.15]:
    for r0 in R0_LIST:
        a, d = tau_s(T, r0)*gs(X_TARGET)/60, tau_D(T, r0)*gD(X_TARGET)/60
        print(f"{T:8.2f} {r0*1e6:8.1f} {tau_s(T, r0)/60:12.1f} {tau_D(T, r0)/60:12.1f} {a:7.1f} {d:6.1f} {a+d:8.1f} {d/(a+d):10.2f}")

# ---------------- figure
X = np.linspace(0, 0.999, 400)
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7.5*cm))
ax = axs[0]
cols = ['tab:blue', 'k', 'tab:orange', 'tab:red']
for T, c in zip(T_CURVE, cols):
    ts, tD = tau_s(T, R0_A), tau_D(T, R0_A)
    ax.plot((ts*gs(X) + tD*gD(X))/60, X, color=c, label=f'{T:.0f} K')
ax.set_xscale('log')
ax.set_xlim(0.1, 1e4)
ax.set_ylim(0, 1)
ax.set_xlabel(r'$t$ (min)')
ax.set_ylabel(r'conversion $X$')
ax.legend(frameon=False, loc='lower right', title=fr'mixed control, $r_0$ = {R0_A*1e6:g} $\mu$m')
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = axs[1]
TT = np.linspace(*T_RANGE, 120)
for r0, c in zip(R0_LIST, ['tab:blue', 'k', 'tab:red']):
    a = np.array([tau_s(t, r0) for t in TT])*gs(X_TARGET)/60
    d = np.array([tau_D(t, r0) for t in TT])*gD(X_TARGET)/60
    ax.semilogy(TT, a + d, color=c, label=fr'$r_0$ = {r0*1e6:g} $\mu$m')
    ax.semilogy(TT, a, color=c, ls=':', lw=.5)
    ax.semilogy(TT, d, color=c, ls='--', lw=.5)
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(fr'time to $X$ = {X_TARGET} (min)')
ax.plot([], [], color='gray', ls=':', lw=.5, label='surface reaction only')
ax.plot([], [], color='gray', ls='--', lw=.5, label='product-layer diffusion only')
ax.set_xlim(*T_RANGE)
ax.set_ylim(0.1, 1e4)
ax.legend(frameon=False, loc='upper right')
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
