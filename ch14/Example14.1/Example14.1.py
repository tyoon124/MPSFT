"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 14 Process Integration, Economic Metrics, and Sustainability Footprints
Example 14.1
Energy balance of the CO2 solvent loop: An extractor operates at 313 K and P_ext between 10 and 40
MPa, and the extract is recovered in a separator at 5 MPa and 318 K, where CO2 is a gas. In this
example, we calculate the shaft work and the heat duties of the pump cycle and the compressor cycle
per kilogram of circulated CO2.

liquid-pump cycle versus gas-compressor cycle.
No command-line arguments: edit the SETTINGS block below and run   python Example14.1.py
CO2 leaves the separator as a gas at (P_SEP, T_SEP) and is returned to the extractor at (P_EXT,
T_EXT).
Pump cycle      : separator gas -> condenser/subcooler (P_SEP, T_SUB) -> pump (ETA_P) -> heater to
T_EXT
-> extractor -> pressure-reducing valve (isenthalpic) -> separator heater to T_SEP.
  Compressor cycle: separator gas -> compressor (single stage, ETA_C) -> cooler to T_EXT
-> extractor -> pressure-reducing valve (isenthalpic) -> separator heater to T_SEP. All duties are
per kg of circulated CO2 (Span-Wagner EoS via CoolProp). The solute is neglected. The compressor
work is also estimated with the ideal-gas formula, w = G/(G-1) R T1/M [r^((G-1)/G) - 1]/ETA_C
with G (Gamma) the ideal-gas heat-capacity ratio (K_IG). Panel
A: both cycles on the pressure-enthalpy diagram for P_EXT = P_A.   Panel B: shaft work and heat
duties vs P_EXT.
Produces Fig. 14.1 (figure14.1.pdf).   Requires: numpy, matplotlib, CoolProp.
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
P_SEP   = 5.0                   # separator pressure [MPa]
T_SEP   = 318.15                # separator temperature [K] (CO2 leaves as gas)
T_EXT   = 313.15                # extractor temperature [K]
T_SUB   = 278.15                # temperature of the subcooled liquid at the pump inlet [K]
ETA_P   = 0.75                  # isentropic efficiency of the pump [-]
ETA_C   = 0.75                  # isentropic efficiency of the compressor [-]
K_IG    = 1.29                  # ideal-gas heat-capacity ratio of CO2 near 300 K [-]
P_A     = 30.0                  # extraction pressure of panel A [MPa]
P_LIST  = np.linspace(10.0, 40.0, 31)   # extraction pressures of panel B [MPa]
SAVE_FIG = "figure14.1.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54
F = 'CO2'
R = 8.314462618
M = PropsSI('M', F)          # kg/mol

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- hTP
- sTP
- hPS
- TPH
- pump_cycle
- comp_cycle
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def hTP(T, P):
    return PropsSI('H', 'T', T, 'P', P*1e6, F)/1e3      # kJ/kg
def sTP(T, P):
    return PropsSI('S', 'T', T, 'P', P*1e6, F)/1e3      # kJ/kg K
def hPS(P, s):
    return PropsSI('H', 'P', P*1e6, 'S', s*1e3, F)/1e3
def TPH(P, h):
    return PropsSI('T', 'P', P*1e6, 'H', h*1e3, F)

def pump_cycle(Pe):
    h1 = hTP(T_SEP, P_SEP)
    h2 = hTP(T_SUB, P_SEP)
    s2 = sTP(T_SUB, P_SEP)
    h3 = h2 + (hPS(Pe, s2) - h2)/ETA_P
    h4 = hTP(T_EXT, Pe)
    h5 = h4
    st = [(P_SEP, h1), (P_SEP, h2), (Pe, h3), (Pe, h4), (P_SEP, h5), (P_SEP, h1)]
    return dict(W=h3 - h2, Q_cool=h1 - h2, Q_heat=h4 - h3, Q_sep=h1 - h5, states=st, T3=TPH(Pe, h3), T5=TPH(P_SEP, h5))

def comp_cycle(Pe):
    h1 = hTP(T_SEP, P_SEP)
    s1 = sTP(T_SEP, P_SEP)
    h2 = h1 + (hPS(Pe, s1) - h1)/ETA_C
    h3 = hTP(T_EXT, Pe)
    h4 = h3
    st = [(P_SEP, h1), (Pe, h2), (Pe, h3), (P_SEP, h4), (P_SEP, h1)]
    W_ig = K_IG/(K_IG - 1)*R*T_SEP/M*((Pe/P_SEP)**((K_IG - 1)/K_IG) - 1)/ETA_C/1e3
    return dict(W=h2 - h1, Q_cool=h2 - h3, Q_heat=0.0, Q_sep=h1 - h4, W_ig=W_ig, states=st, T2=TPH(Pe, h2))

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate and plot the results
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

pc = [pump_cycle(p) for p in P_LIST]
cc = [comp_cycle(p) for p in P_LIST]
print(f"P_SEP = {P_SEP} MPa, T_SEP = {T_SEP} K, T_EXT = {T_EXT} K, T_SUB = {T_SUB} K, Tsat(P_SEP) = "
      f"{PropsSI('T','P',P_SEP*1e6,'Q',0,F):.2f} K")
print(" P_ext | pump: W  Q_cool Q_heat Q_sep  T_valve_out | comp: W  W_ideal-gas  Q_cool Q_sep  T_comp_out   [kJ/kg, K]")
for p, a, b in zip(P_LIST, pc, cc):
    if abs(p % 5) < 1e-9:
        print(f"{p:6.1f} | {a['W']:6.1f} {a['Q_cool']:6.1f} {a['Q_heat']:6.1f} {a['Q_sep']:6.1f} {a['T5']:7.1f}"
              f" | {b['W']:6.1f} {b['W_ig']:6.1f} {b['Q_cool']:6.1f} {b['Q_sep']:6.1f} {b['T2']:7.1f}")
a = pump_cycle(P_A)
b = comp_cycle(P_A)
x5 = PropsSI('Q', 'P', P_SEP*1e6, 'H', a['states'][4][1]*1e3, F)
Z1 = PropsSI('Z', 'T', T_SEP, 'P', P_SEP*1e6, F)
print(f"compressibility factor at the compressor inlet Z1 = {Z1:.3f}; ideal-gas work x Z1 at P_A = {comp_cycle(P_A)['W_ig']*Z1:.1f} kJ/kg")
print(f"P_EXT = {P_A} MPa: vapor quality after the valve = {x5:.3f}; "
      f"pump-cycle W = {a['W']:.1f} kJ/kg = {a['W']/3600:.4f} kWh/kg; compressor W = {b['W']:.1f} kJ/kg = {b['W']/3600:.4f} kWh/kg")

# ---------------- figure
T_isos = [270, 290, 304, 310, 330, 350, 370, 390, 410]   # isotherms of panel A [K]
CMAP = mpl.colormaps['viridis']
norm = mpl.colors.Normalize(vmin=min(T_isos), vmax=max(T_isos))  # color = temperature (shared by the colorbar)
colors = [CMAP(norm(T)) for T in T_isos]
fig = plt.figure(figsize=(19*cm, 8*cm))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.035, 0.30, 1], wspace=0.05,   # A | colorbar | gap | B
                      left=0.075, right=0.985, top=0.97, bottom=0.13)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 3])]
cax = fig.add_subplot(gs[0, 1])                                  # vertical colorbar to the right of panel A
ax = axs[0]
Tt = np.linspace(PropsSI('Ttriple', F) + 0.5, PropsSI('Tcrit', F) - 0.05, 300)
hl = PropsSI('H', 'T', Tt, 'Q', 0, F)/1e3
hv = PropsSI('H', 'T', Tt, 'Q', 1, F)/1e3
ps = PropsSI('P', 'T', Tt, 'Q', 0, F)/1e6
ax.plot(np.r_[hl, hv[::-1]], np.r_[ps, ps[::-1]], color='k', lw=.5)
for counter,T_iso in enumerate(T_isos):
    PP = np.logspace(np.log10(3.0), np.log10(50.0), 300)
    hh = []
    for p in PP:
        try:
            hh.append(hTP(T_iso, p))
        except ValueError:
            hh.append(np.nan)
    hh = np.array(hh)
    ax.plot(hh, PP, color=colors[counter], lw=.5, ls='-')
    """
    ax.text(hh[-1]+20, 34, f'{T_iso} K', 
            color='k', fontsize=6, ha='center', va='bottom',
            fontweight='bold')
    """

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Define functions
- draw
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
    
def draw(st, col, lab):
    for (p1, h1), (p2, h2) in zip(st[:-1], st[1:]):
        if abs(p1 - p2) < 1e-9:                          # isobaric step
            ax.plot([h1, h2], [p1, p2], color=col)
        else:                                            # pump/compressor or valve
            ax.plot([h1, h2], [p1, p2], color=col, ls='--' if h1 == h2 else '-')
    ax.plot([s[1] for s in st[:-1]], [s[0] for s in st[:-1]], 'o', mfc='white', mec=col, ms=2.5, mew=.5)
    ax.plot([], [], color=col, label=lab)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
6. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
draw(a['states'], 'tab:blue', 'pump cycle')
draw(b['states'], 'tab:red', 'compressor cycle')
ax.set_yscale('log')
ax.set_xlim(180, 620)
ax.set_yticks([3, 5, 10, 20, 30, 50])
ax.set_yticklabels(['3', '5', '10', '20', '30', '50'])
ax.minorticks_off()
ax.set_xlabel(r'$h$ (kJ kg$^{-1}$)')
ax.set_ylabel(r'$p$ (MPa)')
ax.set_ylim([3,40])
ax.legend(frameon=False, loc='center', bbox_to_anchor=(0.37, 0.12))
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation='vertical')
cb.set_label(r'isotherm $T$ (K)')
cb.outline.set_linewidth(.5)
cb.ax.tick_params(width=.5)
ax = axs[1]
ax.plot(P_LIST, [x['W'] for x in pc], color='tab:blue', label=r'$w$, pump')
ax.plot(P_LIST, [x['W'] for x in cc], color='tab:red', label=r'$w$, compressor')
ax.plot(P_LIST, [x['W_ig'] for x in cc], color='tab:red', ls=':', label=r'$w$, compressor (ideal gas)')
ax.plot(P_LIST, [x['Q_sep'] for x in pc], color='k', label=r'$q_\mathrm{sep}$ (both cycles)')
ax.plot(P_LIST, [x['Q_cool'] for x in pc], color='k', ls='--', label=r'$q_\mathrm{cond}$, pump cycle')
ax.set_xlabel(r'$p_\mathrm{ext}$ (MPa)')
ax.set_ylabel(r'work or heat per kg CO$_2$ (kJ kg$^{-1}$)')
ax.set_xlim(P_LIST[0], P_LIST[-1])
ax.set_ylim(0, 350)
ax.legend(frameon=False, loc='upper left', ncol=2)
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
