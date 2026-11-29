"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 15 Regulatory, Safety, and Hazard Mitigation in Supercritical Fluid Processes
Example 15.3
Discharge of supercritical CO2 through a relief nozzle: A relief device protects the lycopene
extractor at 35 MPa and 333 K. In this example, we calculate the choked mass flux with the HEM, the
omega method, and the ideal-gas formula, and the flow area needed to relieve 2 kg s^-1.

No command-line arguments: edit the SETTINGS block below and run   python Example15.3.py
For stagnation conditions (T0, P0) upstream of an ideal nozzle the script evaluates
  (i)   HEM: isentropic, homogeneous, equilibrium expansion with the Span-Wagner EoS (CoolProp):
             G(P) = rho(P, s0) * sqrt( 2 [h0 - h(P, s0)] ),   choked flux G* = max over P,
  (ii)  omega method (Leung 1986; two-point form of API 520 Part I, Annex C):
             omega = 9 (v9/v0 - 1),  v9 = v(0.9 P0, s0),
critical pressure ratio eta_c from  eta^2 + (w^2 - 2w)(1 - eta)^2 + 2 w^2 ln(eta) + 2 w^2 (1 - eta)
= 0,
             G* = eta_c sqrt(P0 rho0 / w),  and for eta > eta_c:
             G  = sqrt(-2 [w ln(eta) + (w - 1)(1 - eta)]) sqrt(P0 rho0) / (w (1/eta - 1) + 1),
(iii) ideal gas with the same P0, T0 and gamma:  G* = P0 sqrt(gamma M/(R T0))
(2/(gamma+1))^((gamma+1)/(2(gamma-1))).
Produces Fig. 15.3 (figure15.3.pdf).   Requires: numpy, scipy, matplotlib, CoolProp.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq, minimize_scalar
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
CASE_A     = (333.15, 35.0)               # stagnation state for panel A (T0 [K], P0 [MPa])
T0_LIST    = [313.15, 333.15]             # isotherms for panel B [K]
P0_GRID    = np.linspace(8.0, 40.0, 33)   # stagnation pressures for panel B [MPa]
GAMMA_IG   = 1.29                         # ideal-gas heat-capacity ratio of CO2
P_MIN      = 0.6                          # lowest throat pressure (above the triple point, 0.518 MPa) [MPa]
MDOT       = 2.0                          # required relief rate for the area calculation [kg/s]
KD         = 0.975                        # discharge coefficient of a certified nozzle-type valve (as in the text)
SAVE_FIG   = "figure15.3.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
M_CO2, R = 0.0440098, 8.314462618

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- hem_G
- hem
- omega_par
- eta_crit
- omega_G: P0 in MPa
- omega_Gstar
- ig_Gstar
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def hem_G(P, s0, h0):
    rho = PropsSI('D','P',P*1e6,'S',s0,'CO2')
    hh = PropsSI('H','P',P*1e6,'S',s0,'CO2')
    return rho*np.sqrt(max(2*(h0 - hh), 0.0))

def hem(T0, P0):
    s0 = PropsSI('S','T',T0,'P',P0*1e6,'CO2')
    h0 = PropsSI('H','T',T0,'P',P0*1e6,'CO2')
    Pg = np.linspace(P_MIN, 0.999*P0, 200)
    Gg = [hem_G(P, s0, h0) for P in Pg]
    i = int(np.argmax(Gg))
    res = minimize_scalar(lambda P: -hem_G(P, s0, h0), bounds=(Pg[max(i-1, 0)], Pg[min(i+1, len(Pg)-1)]),
                          method='bounded', options={'xatol':1e-5})
    Pc = res.x
    q = PropsSI('Q','P',Pc*1e6,'S',s0,'CO2')
    return -res.fun, Pc, s0, h0, q

def omega_par(T0, P0):
    s0 = PropsSI('S','T',T0,'P',P0*1e6,'CO2')
    rho0 = PropsSI('D','T',T0,'P',P0*1e6,'CO2')
    v9 = 1/PropsSI('D','P',0.9*P0*1e6,'S',s0,'CO2')
    return 9*(v9*rho0 - 1), rho0

def eta_crit(w):
    f = lambda e: e**2 + (w**2 - 2*w)*(1 - e)**2 + 2*w**2*np.log(e) + 2*w**2*(1 - e)
    return brentq(f, 1e-6, 1 - 1e-9)

def omega_G(eta, w, P0, rho0):            # P0 in MPa
    return np.sqrt(-2*(w*np.log(eta) + (w - 1)*(1 - eta)))*np.sqrt(P0*1e6*rho0)/(w*(1/eta - 1) + 1)

def omega_Gstar(T0, P0):
    w, rho0 = omega_par(T0, P0)
    ec = eta_crit(w)
    return ec*np.sqrt(P0*1e6*rho0/w), ec, w

def ig_Gstar(T0, P0, g=GAMMA_IG):
    return P0*1e6*np.sqrt(g*M_CO2/(R*T0))*(2/(g + 1))**((g + 1)/(2*(g - 1)))

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate and plot the results
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- table
print(" T0 [K]  P0 [MPa]  rho0   omega  eta_c  | G* HEM   P*_HEM  x*  | G* omega | G* ideal gas   [kg m-2 s-1]")
for T0 in T0_LIST:
    for P0 in (8.0, 10.0, 15.0, 25.0, 35.0):
        Gh, Ph, s0, h0, q = hem(T0, P0)
        Go, ec, w = omega_Gstar(T0, P0)
        Gi = ig_Gstar(T0, P0)
        rho0 = PropsSI('D','T',T0,'P',P0*1e6,'CO2')
        xs = f"{q:4.2f}" if 0 <= q <= 1 else " 1ph"
        print(f"{T0:7.2f}  {P0:6.1f}  {rho0:6.0f}  {w:5.2f}  {ec:5.3f}  | {Gh:7.0f}  {Ph:6.2f}  {xs} | {Go:7.0f}  | {Gi:7.0f}")
T0, P0 = CASE_A
Gh, Ph, s0, h0, q = hem(T0, P0)
Go, ec, w = omega_Gstar(T0, P0)
Gi = ig_Gstar(T0, P0)
for name, G in (('HEM', Gh), ('omega', Go), ('ideal gas', Gi)):
    print(f"Area for {MDOT} kg/s at {P0} MPa, {T0} K ({name:9s}): A = {MDOT/(KD*G)*1e6:6.1f} mm2")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 6.5*cm))
Pth = np.linspace(P_MIN, 0.999*P0, 300)
GH = np.array([hem_G(P, s0, h0) for P in Pth])
eta = Pth/P0
GO = np.where(eta >= ec, omega_G(np.clip(eta, ec, 1-1e-9), w, P0, PropsSI('D','T',T0,'P',P0*1e6,'CO2')), np.nan)
axs[0].plot(Pth, GH/1e3, color='k', label='HEM (Span–Wagner)')
axs[0].plot(Pth, GO/1e3, color='k', ls='--', label=f'omega method ($\\omega$ = {w:.2f})')
axs[0].plot(Ph, Gh/1e3, 'o', mfc='white', mec='k', ms=3, mew=.6)
axs[0].plot(ec*P0, Go/1e3, 's', mfc='white', mec='k', ms=3, mew=.6)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Define functions
- two_phase: +1 inside the saturation dome, -1 outside
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
def two_phase(P):                          # +1 inside the saturation dome, -1 outside
    q_ = PropsSI('Q','P',P*1e6,'S',s0,'CO2')
    return 1.0 if 0.0 <= q_ <= 1.0 else -1.0

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
6. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
lo, hi = P_MIN, 0.999*P0                    # bisection for the pressure at which the expansion path enters the dome
if two_phase(lo) > 0 and two_phase(hi) < 0:
    for _ in range(40):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if two_phase(mid) > 0 else (lo, mid)
    Psat_dome = 0.5*(lo + hi)
    print(f"isentrope from {P0} MPa, {T0} K enters the two-phase region at {Psat_dome:.2f} MPa")
else:
    Psat_dome = None
if Psat_dome:
    axs[0].axvline(Psat_dome, color='gray', ls=':', lw=.5)
    axs[0].text(Psat_dome, 1, ' saturation', color='gray', rotation=90, va='bottom', ha='right')
axs[0].set_xlabel('Throat pressure (MPa)')
axs[0].set_ylabel(r'Mass flux $G$ (10$^3$ kg m$^{-2}$ s$^{-1}$)')
axs[0].set_xlim(0, P0)
axs[0].set_ylim(0, None)
axs[0].legend(frameon=False, loc='upper right')
cols = plt.cm.viridis(np.linspace(0.0, 0.6, len(T0_LIST)))
for T0b, c in zip(T0_LIST, cols):
    GHb = [hem(T0b, P)[0] for P in P0_GRID]
    GOb = [omega_Gstar(T0b, P)[0] for P in P0_GRID]
    GIb = [ig_Gstar(T0b, P) for P in P0_GRID]
    axs[1].plot(P0_GRID, np.array(GHb)/1e3, color=c, label=f'{T0b:.0f} K, HEM')
    axs[1].plot(P0_GRID, np.array(GOb)/1e3, color=c, ls='--', label=f'{T0b:.0f} K, omega')
    axs[1].plot(P0_GRID, np.array(GIb)/1e3, color=c, ls=':', label=f'{T0b:.0f} K, ideal gas')
axs[1].set_xlabel('Stagnation pressure $p_0$ (MPa)')
axs[1].set_ylabel(r'Choked mass flux $G^*$ (10$^3$ kg m$^{-2}$ s$^{-1}$)')
axs[1].set_xlim(P0_GRID[0], P0_GRID[-1])
axs[1].set_ylim(0, None)
axs[1].legend(frameon=False, loc='upper left')
for ax, l in zip(axs, 'AB'):
    ax.text(-0.15, 0.95, l, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("\nsaved", SAVE_FIG)
