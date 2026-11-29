"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 15 Regulatory, Safety, and Hazard Mitigation in Supercritical Fluid Processes
Example 15.1
Stored energy of supercritical CO2 and water and the overpressure of a vessel burst: A 1.2 m^3
scCO_2 extractor (35 MPa, 333 K), a 2 m^3 subcritical leaching reactor (4 MPa, 473 K), and a 10 L
tubular SCWO reactor (25 MPa, 873 K) are compared. In this example, we calculate their stored
energies, the solid fraction of the expanded CO2, and the distances at which the blast overpressure
of a burst falls to 14 and 70 kPa.

No command-line arguments: edit the SETTINGS block below and run   python Example15.1.py
For a closed vessel of volume V filled with CO2 or water at (T1, P1) the script evaluates
(i)   the isentropic expansion energy E_s = m (u1 - u2s), state 2s = isentropic expansion to P0
(CCPS / Baker method),
  (ii)  the closed-system exergy (thermodynamic availability, Crowl 1992), an upper bound:
        E_A = m [ (u1 - u0) + P0 (v1 - v0) - T0 (s1 - s0) ],  dead state (T0, P0),
(iii) the ideal-gas isentropic expansion energy for the same P1, V, gamma:  E_ig = P1 V/(g-1) [1 -
(P0/P1)^((g-1)/g)],
(iv)  the solid (dry-ice) fraction of CO2 after isentropic and after isenthalpic (throttling)
expansion to 1 atm,
(v)   the TNT equivalent (surface burst, factor 2) and the side-on overpressure vs distance
(Kinney-Graham). Below the CO2 triple point (216.59 K) CoolProp is not valid; the sublimation state
at 1 atm (194.7 K) is built from the vapor at 1 atm and 220 K (CoolProp, Span-Wagner) with a
constant cp, and the enthalpy of sublimation (25.23 kJ/mol).
Produces Fig. 15.1 (figure15.1.pdf).   Requires: numpy, scipy, matplotlib, CoolProp.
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
T0, P0      = 293.15, 101325.0            # ambient / dead state [K, Pa]
CO2_T       = [313.15, 333.15]            # CO2 isotherms for panel A [K]
P_GRID      = np.linspace(8.0, 50.0, 85)  # pressure grid for panel A [MPa]
GAMMA_IG    = 1.29                        # ideal-gas heat-capacity ratio of CO2 at ambient temperature
CASES = [  # (label, fluid, T1 [K], P1 [MPa], V [m3])  -> printed table and panel B
    ('scCO2 extractor',     'CO2',   333.15, 35.0, 1.2),
    ('Subcritical leaching','Water', 473.15,  4.0, 2.0),
    ('SCWO tubular reactor','Water', 873.15, 25.0, 0.01),
]
GAMMA_WATER = 1.33                        # ideal-gas gamma of steam (for the ideal-gas comparison)
E_TNT       = 4686.0                      # TNT blast energy [kJ/kg] (1120 cal/g)
SURFACE     = 2.0                         # surface-burst factor (reflection from the ground)
DP_LIMITS   = [14.0, 70.0]                # overpressure thresholds [kPa]: partial collapse of house walls and roofs, probable total destruction of buildings
R_GRID      = np.logspace(0, 2.5, 300)    # distance grid for panel B [m]
SAVE_FIG    = "figure15.1.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Set constants and grids
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
cm = 1/2.54
M_CO2, DH_SUB, T_SUB = 0.0440098, 25.23e3, 194.67      # kg/mol, J/mol (Giauque & Egan 1937), K at 1 atm
T_REF = 220.0                                           # vapor reference just above the triple point

# ---------------- CO2 vapor and solid at 1 atm below the triple point (constant cp from 220 K)
h_r = PropsSI('H','T',T_REF,'P',P0,'CO2')
s_r = PropsSI('S','T',T_REF,'P',P0,'CO2')
cp_r = PropsSI('C','T',T_REF,'P',P0,'CO2')
R_CO2 = 8.314462618/M_CO2

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Define functions
- co2_vap_low: h, s, u of CO2 vapor at P0 and T < 220 K (ideal-gas-like)
- state_after_expansion: Final state at P0 after isentropic (s1 given) or isenthalpic (h1 given)
expansion.
- energies: Energies per unit vessel volume [MJ/m3] and the solid fractions. P1 in MPa.
- kinney_graham: Side-on overpressure ratio ps/pa vs scaled distance Z [m kg^-1/3] for a TNT surface
burst (Kinney & Graham 198
- distance_for
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
def co2_vap_low(T):                        # h, s, u of CO2 vapor at P0 and T < 220 K (ideal-gas-like)
    h = h_r - cp_r*(T_REF - T)
    s = s_r - cp_r*np.log(T_REF/T)
    return h, s, h - R_CO2*T
h_v, s_v, u_v = co2_vap_low(T_SUB)
l_sub = DH_SUB/M_CO2
h_sol, s_sol = h_v - l_sub, s_v - l_sub/T_SUB
u_sol = h_sol - P0/1560.0   # solid density 1560 kg/m3

def state_after_expansion(fluid, s1=None, h1=None):
    """Final state at P0 after isentropic (s1 given) or isenthalpic (h1 given) expansion.
    Returns (u2, solid fraction, T2)."""
    if fluid == 'Water':
        if s1 is not None:
            return PropsSI('U','P',P0,'S',s1,'Water'), 0.0, PropsSI('T','P',P0,'S',s1,'Water')
        return PropsSI('U','P',P0,'H',h1,'Water'), 0.0, PropsSI('T','P',P0,'H',h1,'Water')
    # CO2
    if s1 is not None:
        if s1 <= s_v:                                       # solid + vapor at 194.7 K
            x = (s1 - s_sol)/(s_v - s_sol)
            return x*u_v + (1-x)*u_sol, 1-x, T_SUB
        if s1 >= s_r:
            return PropsSI('U','P',P0,'S',s1,'CO2'), 0.0, PropsSI('T','P',P0,'S',s1,'CO2')
        T2 = brentq(lambda T: co2_vap_low(T)[1] - s1, T_SUB, T_REF)
        return co2_vap_low(T2)[2], 0.0, T2
    if h1 <= h_v:
        x = (h1 - h_sol)/(h_v - h_sol)
        return x*u_v + (1-x)*u_sol, 1-x, T_SUB
    if h1 >= h_r:
        return PropsSI('U','P',P0,'H',h1,'CO2'), 0.0, PropsSI('T','P',P0,'H',h1,'CO2')
    T2 = brentq(lambda T: co2_vap_low(T)[0] - h1, T_SUB, T_REF)
    return co2_vap_low(T2)[2], 0.0, T2

def energies(fluid, T1, P1, V, gamma):
    """Energies per unit vessel volume [MJ/m3] and the solid fractions. P1 in MPa."""
    p = P1*1e6
    rho = PropsSI('D','T',T1,'P',p,fluid)
    u1 = PropsSI('U','T',T1,'P',p,fluid)
    s1 = PropsSI('S','T',T1,'P',p,fluid)
    h1 = PropsSI('H','T',T1,'P',p,fluid)
    u2, fs_s, T2 = state_after_expansion(fluid, s1=s1)
    u2h, fs_h, T2h = state_after_expansion(fluid, h1=h1)
    # dead state: CO2 as gas, water as liquid at (T0, P0)
    u0 = PropsSI('U','T',T0,'P',P0,fluid)
    s0 = PropsSI('S','T',T0,'P',P0,fluid)
    v0 = 1/PropsSI('D','T',T0,'P',P0,fluid)
    e_s = rho*(u1 - u2)/1e6
    e_A = rho*((u1 - u0) + P0*(1/rho - v0) - T0*(s1 - s0))/1e6
    e_ig = p/(gamma - 1)*(1 - (P0/p)**((gamma - 1)/gamma))/1e6
    return dict(rho=rho, e_s=e_s, e_A=e_A, e_ig=e_ig, fs_s=fs_s, fs_h=fs_h, T2=T2, T2h=T2h, V=V)

def kinney_graham(Z):
    """Side-on overpressure ratio ps/pa vs scaled distance Z [m kg^-1/3] for a TNT surface burst (Kinney & Graham 1985)."""
    return 808*(1 + (Z/4.5)**2)/np.sqrt((1 + (Z/0.048)**2)*(1 + (Z/0.32)**2)*(1 + (Z/1.35)**2))

def distance_for(dp_kPa, m_tnt):
    Z = brentq(lambda z: kinney_graham(z) - dp_kPa*1e3/P0, 0.5, 200.0)
    return Z*m_tnt**(1/3), Z

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- table of the three cases
print(f"CO2 sublimation state at 1 atm: T = {T_SUB} K, h_v = {h_v/1e3:.1f} kJ/kg, s_v = {s_v/1e3:.3f} kJ/kg/K (CoolProp IIR reference)")
print("\ncase                     rho     E_s     E_A     E_ig   E_s/E_ig  solid(s)  solid(h)  T2s[K]  |  E_s,tot[MJ]  m_TNT[kg]   r14[m]  r70[m]")
res = {}
for lab, fl, T1, P1, V in CASES:
    g = GAMMA_IG if fl == 'CO2' else GAMMA_WATER
    e = energies(fl, T1, P1, V, g)
    res[lab] = e
    E = e['e_s']*V
    m_tnt = SURFACE*E*1e3/E_TNT
    r14, Z14 = distance_for(DP_LIMITS[0], m_tnt)
    r70, Z70 = distance_for(DP_LIMITS[1], m_tnt)
    e['m_tnt'] = m_tnt
    print(f"{lab:22s} {e['rho']:6.0f} {e['e_s']:7.1f} {e['e_A']:7.1f} {e['e_ig']:7.1f}   {e['e_s']/e['e_ig']:5.2f}"
          f"    {e['fs_s']:5.2f}     {e['fs_h']:5.2f}   {e['T2']:6.1f}  |  {E:9.2f}  {m_tnt:9.3f}  {r14:7.1f} {r70:7.1f}")
print(f"(scaled distances: Z = {Z14:.2f} m/kg^1/3 at {DP_LIMITS[0]} kPa, {Z70:.2f} m/kg^1/3 at {DP_LIMITS[1]} kPa)")
# isenthalpic flash fraction of the subcritical water case, for comparison with the textbook formula
hf = PropsSI('H','P',P0,'Q',0,'Water')
hg = PropsSI('H','P',P0,'Q',1,'Water')
h1 = PropsSI('H','T',473.15,'P',4e6,'Water')
print(f"water 473 K, 4 MPa: isenthalpic vapor fraction at 1 atm = {(h1-hf)/(hg-hf):.3f}")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 6.5*cm))
cols = plt.cm.viridis(np.linspace(0.0, 0.6, len(CO2_T)))
for T1, c in zip(CO2_T, cols):
    E = np.array([[energies('CO2', T1, p, 1.0, GAMMA_IG)[k] for k in ('e_s','e_A','e_ig')] for p in P_GRID]).T
    axs[0].plot(P_GRID, E[0], color=c, label=f'{T1:.0f} K, isentropic')
    axs[0].plot(P_GRID, E[1], color=c, ls='--', label=f'{T1:.0f} K, exergy')
axs[0].plot(P_GRID, E[2], color='gray', ls=':', label='ideal gas')
axs[0].set_xlabel('$p_1$ (MPa)')
axs[0].set_ylabel(r'Energy per vessel volume (MJ m$^{-3}$)')
axs[0].set_xlim(P_GRID[0], P_GRID[-1])
axs[0].set_ylim(0, None)
axs[0].legend(frameon=False, loc='upper left')
lst = ['-', '--', ':']
for (lab, fl, T1, P1, V), ls in zip(CASES, lst):
    Z = R_GRID/res[lab]['m_tnt']**(1/3)
    axs[1].plot(R_GRID, kinney_graham(Z)*P0/1e3, color='k', ls=ls, label=f'{lab.replace("scCO2", "scCO$_2$")} ({V:g} m$^3$)')
for dp in DP_LIMITS:
    axs[1].axhline(dp, color='gray', lw=.5)
    axs[1].text(R_GRID[-1], dp*1.06, f'{dp:.0f} kPa', color='gray', ha='right', va='bottom')
axs[1].set_xscale('log')
axs[1].set_yscale('log')
axs[1].set_xlim(R_GRID[0], R_GRID[-1])
axs[1].set_ylim(1, 3000)
axs[1].set_xlabel('Distance (m)')
axs[1].set_ylabel(r'Side-on overpressure $\Delta p_\mathrm{s}$ (kPa)')
axs[1].legend(frameon=False, loc='upper right')
for ax, l in zip(axs, 'AB'):
    ax.text(-0.15, 0.95, l, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("\nsaved", SAVE_FIG)
