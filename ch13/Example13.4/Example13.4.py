"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 13 Electrochemistry in Sub- and Supercritical Fluids
Example 13.4
Pourbaix diagrams of cobalt from ambient to supercritical water: Cobalt is a target metal of
hydrothermal leaching and an alloying element of reactor materials. In this example, we construct
the Co-H2O potential-pH diagram at 298, 473, and 573 K and 25 MPa, and at 673 K and 40 MPa, a
supercritical state with a liquid-like density, and follow how its lines move with temperature.

No command-line arguments: edit the SETTINGS block below and run   python Example13.4.py
For each (T, P) the script
(i)   computes, with the revised HKF model (aqueous species) and Maier-Kelley heat capacities
(solids) of the OBIGT
database in pychnosz (Python version of CHNOSZ), the equilibrium constant of the formation reaction
of every
        Co species from cobalt metal,
Co(cr) + c H2O  ->  Co_aH_bO_c^z + (2c - b) H+ + (2c - b + z) e-        (written per Co atom),
(ii)  finds on a (pH, E) grid the species with the lowest Gibbs energy per Co atom, for a fixed
activity of the
        dissolved species (A_AQ), i.e. the predominance/stability field of each species,
(iii) draws the water stability lines (H2/H+ and O2/H2O at 1 bar gas fugacity) and the neutral pH =
pKw/2,
(iv)  tabulates, along an isobar, pKw/2, the pH of the Co2+/CoO(cr) boundary, the potential of the
Co(cr)/Co2+
boundary and the standard potential of O2/H2O. Potentials E are on the standard hydrogen electrode
scale at the same T and P (convention G(H+) = G(e-) = 0 at all T; the electron is therefore written as
1/2 H2(gas) - H+, because the OBIGT species e- is not on this scale above 298 K).
Produces Fig. 13.4 (figure13.4.pdf).   Requires: numpy, matplotlib, pandas, pychnosz (pip install
pychnosz).
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import warnings
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pychnosz as chnosz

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
CASES_K = [(298.15, 25), (473.15, 25), (573.15, 25), (673.15, 40)]   # (T [K], p [MPa]) of the four diagrams
A_AQ    = 1e-6                     # activity of every dissolved Co species
PH_RANGE = (0.0, 14.0)
E_RANGE = (-1.2, 1.6)
N_GRID = 401
# Co species: (OBIGT name, state, formula counts a = Co, b = H, c = O, charge z, label on the diagram)
SPECIES = [('cobalt',          'cr', 1, 0, 0,  0, 'Co'),
           ('cobalt monoxide', 'cr', 1, 0, 1,  0, 'CoO'),
           ('Co(OH)2',         'cr', 1, 2, 2,  0, 'Co(OH)$_2$'),
           ('guite',           'cr', 3, 0, 4,  0, 'Co$_3$O$_4$'),
           ('Co+2',            'aq', 1, 0, 0,  2, 'Co$^{2+}$'),
           ('Co+3',            'aq', 1, 0, 0,  3, 'Co$^{3+}$'),
           ('CoOH+',           'aq', 1, 1, 1,  1, 'CoOH$^{+}$'),
           ('CoOH+2',          'aq', 1, 1, 1,  2, 'CoOH$^{2+}$'),
           ('CoO',             'aq', 1, 0, 1,  0, 'CoO(aq)'),
           ('HCoO2-',          'aq', 1, 1, 2, -1, 'HCoO$_2^-$'),
           ('CoO2-2',          'aq', 1, 0, 2, -2, 'CoO$_2^{2-}$')]
P_SWEEP_MPA = 25                   # isobar of the property table and panels E and F [MPa]
T_SWEEP_K = np.arange(298.15, 624, 5)   # temperatures of the sweep [K] (revised HKF loses accuracy near T_pc)
T_PRINT_K = [298.15, 373.15, 423.15, 473.15, 523.15, 573.15, 623.15]
SAVE_FIG = "figure13.4.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
# pychnosz works in deg C and bar
CASES   = [(T - 273.15, p*10) for T, p in CASES_K]
P_SWEEP = P_SWEEP_MPA*10
T_SWEEP = T_SWEEP_K - 273.15
T_PRINT = [T - 273.15 for T in T_PRINT_K]
cm = 1/2.54
R, F, LN10 = 8.314462618, 96485.33212, np.log(10)
warnings.filterwarnings('ignore')
chnosz.reset()

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- logK: log10 K of a reaction at T [deg C], P [bar] (array over T).
- formation: log K, n_H, n_e per Co atom of  Co(cr) + c H2O -> sp + nH H+ + ne e- .
- water_props
- diagram: index of the species with the lowest Gibbs energy per Co atom on a (pH, E) grid.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def logK(names, coeffs, states, T, P):
    """log10 K of a reaction at T [deg C], P [bar] (array over T)."""
    r = chnosz.subcrt(names, coeffs, state=states, T=np.atleast_1d(T).astype(float), P=P, messages=False)
    return np.asarray(r.out['logK'], dtype=float)

def formation(sp, T, P):
    """log K, n_H, n_e per Co atom of  Co(cr) + c H2O -> sp + nH H+ + ne e- ."""
    name, state, a, b, c, z, _ = sp
    nH, ne = 2*c - b, 2*c - b + z
    if name == 'cobalt':
        return np.zeros(np.size(T)), 0.0, 0.0
    names, coef, st = ['cobalt', name], [-a, 1], ['cr', state]
    if c:
        names.append('H2O')
        coef.append(-c)
        st.append('liq')
    if nH:
        names.append('H+')
        coef.append(nH)
        st.append('aq')
    if ne:                                                     # e- = 1/2 H2(gas) - H+ (SHE scale at T)
        names.append('H2')
        coef.append(ne/2)
        st.append('gas')
        if 'H+' in names:
            coef[names.index('H+')] -= ne
        else:
            names.append('H+')
            coef.append(-ne)
            st.append('aq')
    return logK(names, coef, st, T, P)/a, nH/a, ne/a

def water_props(T, P):
    pKw = -logK(['H2O', 'H+', 'OH-'], [-1, 1, 1], ['liq', 'aq', 'aq'], T, P)
    lkO2 = logK(['H2O', 'O2', 'H2'], [-2, 1, 2], ['liq', 'gas', 'gas'], T, P)
    return pKw, -lkO2/4                                       # pKw and log K per electron of O2/H2O

def diagram(T, P):
    """index of the species with the lowest Gibbs energy per Co atom on a (pH, E) grid."""
    pH = np.linspace(*PH_RANGE, N_GRID)
    E = np.linspace(*E_RANGE, N_GRID)
    PH, EE = np.meshgrid(pH, E)
    k = R*(T + 273.15)*LN10/F                                  # V per unit of pe
    G = np.empty((len(SPECIES),) + PH.shape)
    for i, sp in enumerate(SPECIES):
        lk, nH, ne = formation(sp, T, P)
        la = np.log10(A_AQ)/sp[2] if sp[1] == 'aq' else 0.0
        G[i] = -lk[0] + la - nH*PH - ne*EE/k                    # Delta G / (RT ln 10) per Co atom
    return pH, E, np.argmin(G, axis=0)

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- isobaric sweep
pKw, lO2 = water_props(T_SWEEP, P_SWEEP)
kT = R*(T_SWEEP + 273.15)*LN10/F
E_O2 = lO2*kT                                                  # standard potential of O2/H2O [V]
lk_Co2, _, _ = formation(SPECIES[4], T_SWEEP, P_SWEEP)        # Co -> Co2+ + 2e-
lk_CoO, _, _ = formation(SPECIES[1], T_SWEEP, P_SWEEP)        # Co + H2O -> CoO + 2H+ + 2e-
E_Co = (-lk_Co2 + np.log10(A_AQ))/2*kT                         # Co/Co2+ boundary potential
pH_hyd = (lk_Co2 - lk_CoO - np.log10(A_AQ))/2                  # Co2+ + H2O = CoO + 2H+ boundary pH
rho = np.asarray(chnosz.water('rho', T=T_SWEEP + 273.15, P=P_SWEEP), dtype=float).ravel()
print(f"Co-H2O, a(aq) = {A_AQ:g}, p = {P_SWEEP_MPA} MPa")
print(" T [K]  rho [kg/m3]  pKw/2   pH(Co2+/CoO)  E(Co/Co2+) [V]  E0(O2/H2O) [V]")
for t in T_PRINT:
    j = np.argmin(abs(T_SWEEP - t))
    print(f"{T_SWEEP[j] + 273.15:6.0f} {rho[j]:9.0f} {pKw[j]/2:8.2f} {pH_hyd[j]:10.2f} {E_Co[j]:13.3f} {E_O2[j]:14.3f}")

# ---------------- figure
fig = plt.figure(figsize=(19*cm, 13*cm))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.85])
cmap = mpl.colors.ListedColormap(plt.cm.Pastel1(np.linspace(0, 1, len(SPECIES))))
for n, (T, P) in enumerate(CASES):
    ax = fig.add_subplot(gs[0, n])
    pH, E, idx = diagram(T, P)
    ax.contour(pH, E, idx, levels=np.arange(len(SPECIES)) + 0.5, colors='k', linewidths=.5)
    ax.imshow(idx, origin='lower', extent=[*PH_RANGE, *E_RANGE], aspect='auto', cmap=cmap, vmin=-0.5,
              vmax=len(SPECIES) - 0.5, alpha=.6)
    for i in np.unique(idx):
        yy, xx = np.nonzero(idx == i)
        if xx.size > 2500:
            ax.text(pH[int(np.median(xx))], E[int(np.median(yy))], SPECIES[i][6], ha='center', va='center', fontsize=5.5)
    pkw, lo = water_props(T, P)
    k = R*(T + 273.15)*LN10/F
    ax.plot(pH, -k*pH, 'b--', lw=.5)
    ax.plot(pH, lo[0]*k - k*pH, 'b--', lw=.5)
    ax.axvline(pkw[0]/2, color='gray', ls=':', lw=.5)
    ax.set_xlim(*PH_RANGE)
    ax.set_ylim(*E_RANGE)
    ax.set_xlabel('pH')
    if n == 0:
        ax.set_ylabel(r'$E$ (V vs SHE at $T$)')
    rho_c = float(np.asarray(chnosz.water('rho', T=T + 273.15, P=P)).ravel()[0])
    ax.set_title(f'{T + 273.15:.0f} K, {P/10:.0f} MPa\n$\\rho$ = {rho_c:.0f} kg m$^{{-3}}$', fontsize=6)
    print(f"diagram {T + 273.15:.0f} K, {P/10:.0f} MPa: rho = {rho_c:.0f} kg/m3, pKw/2 = {water_props(T, P)[0][0]/2:.2f}")
    ax.text(-0.3 if n == 0 else -0.15, 1.08, 'ABCD'[n], transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = fig.add_subplot(gs[1, 0:2])
ax.plot(T_SWEEP + 273.15, pKw/2, color='gray', ls=':', label='neutral pH = p$K_\\mathrm{w}$/2')
ax.plot(T_SWEEP + 273.15, pH_hyd, color='k', label=r'Co$^{2+}$/CoO(cr) boundary')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel('pH')
ax.legend(frameon=False, loc='upper right')
ax.text(-0.12, 1.02, 'E', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = fig.add_subplot(gs[1, 2:4])
ax.plot(T_SWEEP + 273.15, E_O2, color='tab:blue', ls='--', label=r'$E^\circ$(O$_2$/H$_2$O)')
ax.plot(T_SWEEP + 273.15, E_O2 - kT*pKw/2, color='tab:blue', label=r'O$_2$/H$_2$O at neutral pH')
ax.plot(T_SWEEP + 273.15, -kT*pKw/2, color='tab:red', label=r'H$^+$/H$_2$ at neutral pH')
ax.plot(T_SWEEP + 273.15, E_Co, color='k', label=r'Co/Co$^{2+}$')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel(r'$E$ (V vs SHE at $T$)')
ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.42))
ax.text(-0.12, 1.02, 'F', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=1.0, h_pad=1.5)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
