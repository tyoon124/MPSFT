"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 13 Electrochemistry in Sub- and Supercritical Fluids
Example 13.2
Diffusion-limited currents in hot compressed water: A redox species with D=1.0x10^-9 m^2 s^-1 at 298
K is oxidized at the diffusion limit. In this example, we estimate how much the diffusion-limited
current at the same molar concentration increases when the solution is heated at 25 and 30 MPa, for
a microdisk electrode and for a rotating disk at a fixed rotation rate.

No command-line arguments: edit the SETTINGS block below and run   python Example13.2.py
Along isobars the script evaluates
(i)   viscosity eta, density rho and kinematic viscosity nu = eta/rho of water (IAPWS via CoolProp),
(ii)  the Stokes-Einstein diffusion coefficient of a solute with a temperature-independent
hydrodynamic radius,
        D(T) = D(298 K) [T / eta(T)] / [298.15 K / eta(298 K)],
  (iii) the steady-state diffusion-limited current at a microdisk electrode, i = 4 n F D c r_d,
(iv)  the Levich current at a rotating disk at fixed rotation rate, i_L = 0.620 n F A D^(2/3)
omega^(1/2) nu^(-1/6) c,
and the enhancement of both currents relative to 298 K at the same molar concentration of the
analyte.
Produces Fig. 13.2 (figure13.2.pdf).   Requires: numpy, matplotlib, CoolProp.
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
P_LIST   = [25.0, 30.0]          # pressures [MPa]
T_RANGE  = (298.15, 700.0)       # temperature range [K]
N_T      = 400
D_298    = 1.0e-9                # diffusion coefficient of the analyte at 298 K [m2/s] (typical small ion or molecule)
N_E      = 1                     # electrons transferred
C_MM     = 1.0                   # analyte concentration [mmol/L]
R_DISK   = 10e-6                 # microdisk radius [m]
T_PRINT  = [298.15, 373.15, 473.15, 573.15, 623.15, 643.15, 653.15, 673.15]
SAVE_FIG = "figure13.2.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
F = 96485.33212

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- props
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def props(T, P):
    eta = PropsSI('V', 'T', T, 'P', P*1e6, 'Water')
    rho = PropsSI('D', 'T', T, 'P', P*1e6, 'Water')
    return eta, rho, eta/rho

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

T = np.linspace(*T_RANGE, N_T)
out = {}
for P in P_LIST:
    eta0, rho0, nu0 = props(298.15, P)
    a = np.array([props(t, P) for t in T])
    eta, rho, nu = a.T
    D = D_298*(T/eta)/(298.15/eta0)
    i_md = 4*N_E*F*D*C_MM*R_DISK                        # A  (c in mol/m3 = mmol/L)
    E_md = D/D_298                                        # microdisk enhancement
    E_rde = (D/D_298)**(2/3)*(nu/nu0)**(-1/6)             # Levich enhancement at fixed omega
    out[P] = dict(eta=eta, rho=rho, nu=nu, D=D, i_md=i_md, E_md=E_md, E_rde=E_rde, eta0=eta0, nu0=nu0)

for P in P_LIST:
    o = out[P]
    print(f"\nP = {P} MPa: eta(298 K) = {o['eta0']*1e6:.1f} uPa s, nu(298 K) = {o['nu0']*1e6:.3f} mm2/s")
    print("   T [K]  eta [uPa s]  eta0/eta  nu [mm2/s]   D [1e-9 m2/s]  i_microdisk [nA]  E_microdisk  E_RDE")
    for t in T_PRINT:
        j = np.argmin(abs(T - t))
        print(f"{T[j]:8.1f} {o['eta'][j]*1e6:10.1f} {o['eta0']/o['eta'][j]:9.1f} {o['nu'][j]*1e6:10.3f}"
              f" {o['D'][j]*1e9:13.1f} {o['i_md'][j]*1e9:15.1f} {o['E_md'][j]:12.1f} {o['E_rde'][j]:7.1f}")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7.5*cm))
ax = axs[0]
for P, ls in zip(P_LIST, ['-', '--']):
    o = out[P]
    ax.semilogy(T, o['eta']*1e6, color='k', ls=ls, label=fr'$\eta$, {P:.0f} MPa')
    ax.semilogy(T, o['nu']*1e8, color='tab:blue', ls=ls, label=fr'$\nu$, {P:.0f} MPa')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(r'$\eta$ ($\mu$Pa s),  $\nu$ (10$^{-2}$ mm$^2$ s$^{-1}$)')
ax.set_xlim(*T_RANGE)
ax.legend(frameon=False, loc='upper right')
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = axs[1]
for P, ls in zip(P_LIST, ['-', '--']):
    o = out[P]
    ax.plot(T, o['E_md'], color='k', ls=ls, label=fr'microdisk ($\propto D$), {P:.0f} MPa')
    ax.plot(T, o['E_rde'], color='tab:red', ls=ls, label=fr'rotating disk ($\propto D^{{2/3}}\nu^{{-1/6}}$), {P:.0f} MPa')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(r'$i_\mathrm{lim}(T)\,/\,i_\mathrm{lim}(298\ \mathrm{K})$')
ax.set_xlim(*T_RANGE)
ax.set_ylim(0, 60)
ax.legend(frameon=False, loc='upper left')
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
