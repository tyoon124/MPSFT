"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 12 Supercritical Water and Hydrothermal Processes
Example 12.4
Equilibrium gas composition of glucose SCWG: The effects of temperature, pressure, and feed
concentration listed in Sec. 12.2.1 can be traced to the chemical equilibrium of Eqs. 12.1 and 12.2
and of methanation. In this example, we calculate the equilibrium of glucose, the usual model
compound for cellulose, in water at 25 MPa.

No command-line arguments: edit the SETTINGS block below and run   python Example12.4.py
Glucose (C6H12O6) in water is assumed to be converted completely to the gas species H2O, H2, CO, CO2
and CH4 (no char, no liquid intermediates). The equilibrium composition at (T, P) minimizes the
Gibbs energy subject to the C, H, O balances; it is found from the two independent reactions
(water-gas shift and methanation), whose equilibrium conditions
sum_i nu_ij ln(y_i phi_i P/P0) = -sum_i nu_ij g_i(T)/RT ,   j = 1, 2 are equivalent to Gibbs energy
minimization under the C, H, O balances for these five species. g_i(T) are the standard Gibbs
energies of the ideal gases (NASA 7-coefficient polynomials of GRI-Mech 3.0, embedded below). The
fugacity coefficients phi_i are either 1 (ideal-gas mixture) or from the Peng-Robinson EoS of
PhasePy with k_ij = 0; in the second case the composition and phi are iterated to self-consistency.
A single fluid phase is assumed, so T >= T_MIN. Panel A: dry-gas mole fractions vs T at the feed
concentration W_A.   Panel B: yields (mol per mol glucose) vs feed concentration.
Produces Fig. 12.4 (figure12.4.pdf).   Requires: numpy, scipy, matplotlib, phasepy.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from phasepy import component, mixture, preos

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
P_MPA     = 25.0                       # pressure [MPa]
T_MIN, T_MAX = 673.15, 1073.15         # temperature range of panel A [K] (673-1073 K, single fluid phase)
W_A       = 0.05                       # glucose mass fraction of the feed in panel A
W_LIST    = np.linspace(0.005, 0.30, 60)     # glucose mass fractions of panel B
T_B       = [873.15, 973.15]           # temperatures of panel B [K]
TABLE     = [(873.15, 0.01), (873.15, 0.05), (873.15, 0.20), (973.15, 0.05)]   # printed (T, w) cases
#             name    Tc [K]   Pc [bar]  omega   atoms C, H, O   NASA-7 coefficients (GRI-Mech 3.0): Tmid, high a1..a7, low a1..a7
SPECIES = {
 "H2O": (647.13, 220.55, 0.345, (0, 2, 1), [1000.0, 3.03399249, 2.17691804e-03, -1.64072518e-07, -9.7041987e-11, 1.68200992e-14, -30004.2971, 4.9667701,
                                             4.19864056, -2.0364341e-03, 6.52040211e-06, -5.48797062e-09, 1.77197817e-12, -30293.7267, -0.849032208]),
 "H2":  (33.19, 13.13, -0.216, (0, 2, 0), [1000.0, 3.3372792, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -950.158922, -3.20502331,
                                             2.34433112, 7.98052075e-03, -1.9478151e-05, 2.01572094e-08, -7.37611761e-12, -917.935173, 0.683010238]),
 "CO":  (132.85, 34.94, 0.045, (1, 0, 1), [1000.0, 2.71518561, 2.06252743e-03, -9.98825771e-07, 2.30053008e-10, -2.03647716e-14, -14151.8724, 7.81868772,
                                             3.57953347, -6.1035368e-04, 1.01681433e-06, 9.07005884e-10, -9.04424499e-13, -14344.086, 3.50840928]),
 "CO2": (304.12, 73.74, 0.225, (1, 0, 2), [1000.0, 3.85746029, 4.41437026e-03, -2.21481404e-06, 5.23490188e-10, -4.72084164e-14, -48759.166, 2.27163806,
                                             2.35677352, 8.98459677e-03, -7.12356269e-06, 2.45919022e-09, -1.43699548e-13, -48371.9697, 9.90105222]),
 "CH4": (190.56, 45.99, 0.011, (1, 4, 0), [1000.0, 0.074851495, 1.33909467e-02, -5.73285809e-06, 1.22292535e-09, -1.0181523e-13, -9468.34459, 18.437318,
                                             5.14987613, -1.36709788e-02, 4.91800599e-05, -4.84743026e-08, 1.66693956e-11, -10246.6476, -4.64130376]),
}
SAVE_FIG  = "figure12.4.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Calculate the results
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
cm = 1/2.54
NAMES = list(SPECIES)
NS = len(NAMES)
M_GLU, M_W = 180.156, 18.015
P0 = 1.0                                                      # standard pressure [bar]
mix = mixture(*[component(name=s, Tc=SPECIES[s][0], Pc=SPECIES[s][1], w=SPECIES[s][2]) for s in NAMES][:2])
for s in NAMES[2:]:
    mix.add_component(component(name=s, Tc=SPECIES[s][0], Pc=SPECIES[s][1], w=SPECIES[s][2]))
eos = preos(mix, 'qmr')                                       # Peng-Robinson, quadratic mixing rule, k_ij = 0

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Define functions
- g_RT: standard Gibbs energy / RT of each species (NASA-7: h/RT - s/R).
- amounts
- equilibrium: equilibrium amounts (mol per mol glucose) at T [K], glucose mass fraction w; phi from
PR if real.
- dry_fractions
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def g_RT(T):
    """standard Gibbs energy / RT of each species (NASA-7: h/RT - s/R)."""
    out = []
    for s in NAMES:
        c = SPECIES[s][4]
        a = c[1:8] if T > c[0] else c[8:15]
        h = a[0] + a[1]*T/2 + a[2]*T**2/3 + a[3]*T**3/4 + a[4]*T**4/5 + a[5]/T
        S = a[0]*np.log(T) + a[1]*T + a[2]*T**2/2 + a[3]*T**3/3 + a[4]*T**4/4 + a[6]
        out.append(h - S)
    return np.array(out)

# Two independent reactions starting from C6H12O6 -> 6 CO + 6 H2:
#   water-gas shift  CO + H2O -> CO2 + H2   (extent a),   methanation  CO + 3 H2 -> CH4 + H2O   (extent m)
NU = np.array([[-1, 1, -1, 1, 0],       # H2O, H2, CO, CO2, CH4
               [ 1, -3, -1, 0, 1]], float)

def amounts(z, nw):
    a, m = z
    return np.array([nw, 6.0, 6.0, 0.0, 0.0]) + a*NU[0] + m*NU[1]

def equilibrium(T, w, real=True):
    """equilibrium amounts (mol per mol glucose) at T [K], glucose mass fraction w; phi from PR if real."""
    P = P_MPA*10.0                                            # bar
    nw = M_GLU*(1 - w)/w/M_W
    lnK = -(NU @ g_RT(T))                                     # ln K of the two reactions
    lnphi = np.zeros(NS)
    def res(u, lnphi):                                       # u = ln of the CO amount and of the CH4 amount
        nCO, nCH4 = np.exp(u)
        m = nCH4
        a = 6.0 - m - nCO                            # extents from n_CO and n_CH4
        n = amounts((a, m), nw)
        if np.any(n <= 0):
            return np.array([1e3, 1e3])
        lny = np.log(n/n.sum()) + lnphi + np.log(P/P0)
        return NU @ lny - lnK
    best = None
    for u0 in ([np.log(3.0), np.log(1.0)], [np.log(0.1), np.log(3.0)], [np.log(1e-3), np.log(0.5)], [np.log(1e-2), np.log(5.5)]):
        u, info, ier, msg = fsolve(res, u0, args=(lnphi,), full_output=True, xtol=1e-12)
        if ier == 1 and np.max(abs(res(u, lnphi))) < 1e-8:
            best = u
            break
    u = best
    for it in range(100):
        if not real:
            break
        n = amounts((6.0 - np.exp(u[1]) - np.exp(u[0]), np.exp(u[1])), nw)
        lp_new = eos.logfugef(n/n.sum(), T, P, 'V')[0]
        if np.max(abs(lp_new - lnphi)) < 1e-10:
            break
        lnphi = lp_new
        u = fsolve(res, u, args=(lnphi,), xtol=1e-12, full_output=True)[0]
    n = amounts((6.0 - np.exp(u[1]) - np.exp(u[0]), np.exp(u[1])), nw)
    return dict(zip(NAMES, n)), u, lnphi

def dry_fractions(n):
    gas = ["H2", "CO", "CO2", "CH4"]
    tot = sum(n[s] for s in gas)
    return {s: n[s]/tot for s in gas}

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- printed table
print(f"P = {P_MPA} MPa.  Yields in mol per mol glucose (ideal-gas / Peng-Robinson); ln phi from PR")
for T, w in TABLE:
    ni, _, _ = equilibrium(T, w, real=False)
    nr, _, lp = equilibrium(T, w, real=True)
    print(f"T = {T:5.0f} K, w = {w*100:4.1f} wt%:  " +
          "  ".join(f"{s} {ni[s]:6.2f}/{nr[s]:6.2f}" for s in ["H2", "CH4", "CO2", "CO"]) +
          "   ln phi: " + " ".join(f"{s} {v:+.2f}" for s, v in zip(NAMES, lp)))

# ---------------- panel A: composition vs T
TT = np.linspace(T_MIN, T_MAX, 81)
YA = {k: {s: [] for s in ["H2", "CO", "CO2", "CH4"]} for k in ("ideal", "PR")}
for T in TT:
    for k, real in (("ideal", False), ("PR", True)):
        y = dry_fractions(equilibrium(T, W_A, real)[0])
        for s in y:
            YA[k][s].append(y[s])
# ---------------- panel B: yields vs feed concentration
YB = {T: {s: [] for s in ["H2", "CH4", "CO2", "CO"]} for T in T_B}
for T in T_B:
    for w in W_LIST:
        n = equilibrium(T, w, True)[0]
        for s in YB[T]:
            YB[T][s].append(n[s])

cols = {"H2": "tab:blue", "CO": "tab:orange", "CO2": "tab:green", "CH4": "tab:red"}
lab = {"H2": r"H$_2$", "CO": "CO", "CO2": r"CO$_2$", "CH4": r"CH$_4$"}
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 8*cm))
ax = axs[0]
for s in ["H2", "CH4", "CO2", "CO"]:
    ax.plot(TT, YA["PR"][s], color=cols[s], label=lab[s])
    ax.plot(TT, YA["ideal"][s], color=cols[s], ls='--')
ax.plot([], [], 'k-', label='Peng–Robinson')
ax.plot([], [], 'k--', label='ideal gas')
ax.set_xlabel(r'$T$ (K)')
ax.set_ylabel('mole fraction in dry gas')
ax.set_ylim(0, 0.75)
ax.set_xlim(T_MIN, T_MAX)
ax.legend(frameon=False, ncol=2, loc='upper left')
ax.text(-0.13, 1.02, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = axs[1]
for T, ls in zip(T_B, ['-', ':']):
    for s in ["H2", "CH4", "CO2", "CO"]:
        ax.plot(W_LIST*100, YB[T][s], color=cols[s], ls=ls, label=lab[s] if T == T_B[0] else None)
    ax.plot([], [], 'k', ls=ls, label=f'{T:.0f} K')
ax.set_xlabel('glucose in feed (wt%)')
ax.set_ylabel('yield (mol per mol glucose)')
ax.set_xlim(0, W_LIST[-1]*100)
ax.set_ylim(0, 12)
ax.legend(frameon=False, ncol=2, loc='upper right')
ax.text(-0.13, 1.02, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
