"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 15 Regulatory, Safety, and Hazard Mitigation in Supercritical Fluid Processes
Example 15.4
LOPA and SIL verification for extractor over-pressure: The back-pressure regulator of the lycopene
extractor fails closed while the high-pressure pump continues to run. In this example, we determine
the SIL of the high-pressure shutdown function and the proof-test interval that its architecture
allows.

No command-line arguments: edit the SETTINGS block below and run   python Example15.4.py
(i)   LOPA:  f_mitigated = f_IE * prod(PFD_IPL) * prod(conditional modifiers);  the required PFD of
the SIF is
PFD_req = f_target / (f_IE * prod(PFD_IPL) * prod(modifiers))  and the SIL follows from the IEC
61511 bands.
(ii)  Simplified IEC 61508-6 equations (low-demand mode, no diagnostics, repair time neglected),
with dangerous
        undetected failure rate lam and common-cause factor beta:
            1oo1: PFD = lam T / 2
            1oo2: PFD = ((1-beta) lam T)^2 / 3 + beta lam T / 2
            2oo3: PFD = ((1-beta) lam T)^2     + beta lam T / 2
Produces Fig. 15.4 (figure15.4.pdf).   Requires: numpy, matplotlib.
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
1. Import packages and set the plot style
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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
# LOPA scenario: back-pressure regulator fails closed -> extractor pressure rises beyond the test pressure -> rupture
F_IE      = 0.1                 # initiating event frequency [1/yr] (failure of a BPCS control loop)
IPLS      = {'pressure relief valve': 1e-2}       # independent protection layers and their PFD
MODIFIERS = {'occupancy of the extractor hall': 0.5}   # conditional modifiers
F_TARGET  = 1e-5                # tolerable frequency for a scenario with a potential fatality [1/yr]
# SIF reliability
LAM_DU    = 2.0e-6              # dangerous undetected failure rate of one channel (sensor + logic + valve) [1/h]
BETA      = 0.05                # common-cause factor
T_GRID    = np.logspace(np.log10(730), np.log10(8760*5), 200)   # proof-test intervals [h], 1 month - 5 years
LAM_B     = [1.0e-6, 2.0e-6, 4.0e-6]   # failure rates for panel B [1/h]
T_PRINT   = [4380, 8760, 17520]         # proof-test intervals for the printed table [h]
SAVE_FIG  = "figure15.4.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
cm = 1/2.54

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Define functions
- pfd
- sil
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def pfd(arch, lam, T, beta=BETA):
    if arch == '1oo1':
        return lam*T/2
    if arch == '1oo2':
        return ((1 - beta)*lam*T)**2/3 + beta*lam*T/2
    if arch == '2oo3':
        return ((1 - beta)*lam*T)**2 + beta*lam*T/2
    raise ValueError(arch)

def sil(p):
    for s, lo in ((4, 1e-5), (3, 1e-4), (2, 1e-3), (1, 1e-2)):
        if lo <= p < 10*lo:
            return s
    return 0 if p >= 0.1 else 4

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

# ---------------- LOPA
prod_ipl = np.prod(list(IPLS.values()))
prod_mod = np.prod(list(MODIFIERS.values()))
f_no_sif = F_IE*prod_ipl*prod_mod
pfd_req = F_TARGET/f_no_sif
print(f"LOPA: f_IE = {F_IE:g}/yr, IPLs {IPLS}, modifiers {MODIFIERS}")
print(f"      mitigated frequency without SIF = {f_no_sif:.1e}/yr; target = {F_TARGET:.0e}/yr")
print(f"      required PFD of the SIF = {pfd_req:.2e}  (risk reduction factor {1/pfd_req:.0f})  -> SIL {sil(pfd_req)}")
print(f"\nPFDavg for lam_DU = {LAM_DU:.1e}/h, beta = {BETA}:")
print("  T [h]     1oo1        1oo2        2oo3")
for T in T_PRINT:
    v = [pfd(a, LAM_DU, T) for a in ('1oo1', '1oo2', '2oo3')]
    print(f"  {T:6d}  {v[0]:.2e} (SIL{sil(v[0])})  {v[1]:.2e} (SIL{sil(v[1])})  {v[2]:.2e} (SIL{sil(v[2])})")
for a in ('1oo1', '1oo2', '2oo3'):
    # longest proof-test interval that meets pfd_req
    ok = T_GRID[np.array([pfd(a, LAM_DU, T) for T in T_GRID]) <= pfd_req]
    print(f"  {a}: longest proof-test interval meeting PFD_req = {ok.max()/8760:.2f} yr" if ok.size else f"  {a}: never meets PFD_req")
print(f"  common-cause floor of 1oo2/2oo3 at T = 8760 h: beta*lam*T/2 = {BETA*LAM_DU*8760/2:.1e}")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 6.5*cm))
bands = [(1e-2, 1e-1, 'SIL 1'), (1e-3, 1e-2, 'SIL 2'), (1e-4, 1e-3, 'SIL 3')]
for ax in axs:
    for k, (lo, hi, lab) in enumerate(bands):
        ax.axhspan(lo, hi, color='0.92' if k % 2 == 0 else '0.97', lw=0, zorder=0)
        ax.text(T_GRID[0]/8760*1.05, lo*1.15, lab, color='0.45', va='bottom', ha='left')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(T_GRID[0]/8760, T_GRID[-1]/8760)
    ax.set_ylim(1e-4, 1e-1)
    ax.set_xlabel(r'Proof-test interval $T_\mathrm{I}$ (yr)')
    ax.set_ylabel(r'PFD$_\mathrm{avg}$')
for a, ls in zip(('1oo1', '1oo2', '2oo3'), ('-', '--', ':')):
    axs[0].plot(T_GRID/8760, [pfd(a, LAM_DU, T) for T in T_GRID], color='k', ls=ls, label=a)
axs[0].axhline(pfd_req, color='C3', lw=.6)
axs[0].text(T_GRID[-1]/8760, pfd_req*1.08, r'PFD$_\mathrm{req}$ (LOPA)', color='C3', ha='right', va='bottom')
axs[0].legend(frameon=False, loc='lower right')
cols = plt.cm.viridis(np.linspace(0.0, 0.7, len(LAM_B)))
for lam, c in zip(LAM_B, cols):
    axs[1].plot(T_GRID/8760, [pfd('1oo1', lam, T) for T in T_GRID], color=c, label=fr'1oo1, $\lambda_\mathrm{{DU}}$ = {lam*1e6:.0f}$\times$10$^{{-6}}$ h$^{{-1}}$')
    axs[1].plot(T_GRID/8760, [pfd('2oo3', lam, T) for T in T_GRID], color=c, ls=':', label=fr'2oo3, $\lambda_\mathrm{{DU}}$ = {lam*1e6:.0f}$\times$10$^{{-6}}$ h$^{{-1}}$')
axs[1].legend(frameon=False, loc='upper left', fontsize=5, ncol=2)
for ax, l in zip(axs, 'AB'):
    ax.text(-0.15, 0.95, l, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("\nsaved", SAVE_FIG)
