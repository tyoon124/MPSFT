"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
Molecular Physics of Supercritical Fluid Technologies
@author: Tae Jun Yoon

Chapter 14 Process Integration, Economic Metrics, and Sustainability Footprints
Example 14.3
Cost of manufacturing and carbon footprint of a batch extraction plant: A plant with two extractors
of volume V operated in parallel extracts a dried plant material at 30 MPa, with the solvent loop of
Examples 14.1 and 14.2. In this example, we estimate the COM per kilogram of extract as a function
of the extraction time for V=0.05, 0.3, and 1.0 m^3, and the carbon footprint of the solvent loop
for three configurations.

No command-line arguments: edit the SETTINGS block below and run   python Example14.3.py
Extraction curve: Y(t) = Y_INF [1 - exp(-t/TAU)]  (kg extract per kg feed), CO2 circulated S/F = Q_S
t (kg CO2/kg feed). Both extractors (volume V each) run the same cycle: batches per year = H_OP / (t
+ T_DEAD), feed per batch = 2 RHO_BED V. COM (Turton et al.):  COM = 0.280 FCI + 2.73 COL + 1.23
(CUT + CRM)    [US$/yr], cooling water neglected. FCI scales with the extractor volume by the
six-tenths rule, FCI = FCI_REF (V/V_REF)^0.6; labor is independent of scale. Utilities per kg of
circulated CO2 (electricity, heat) are those of Example 14.2 at 30 MPa for three configurations:
'pump + chiller + boiler'    : pump work + chiller (Q_C,min/COP_CH); heat Q_H,min from a gas boiler
'pump + heat pump'           : a heat pump lifts Q_H,min from the condenser (COP_HP); rest of the
cooling by the chiller
'compressor, heat-integrated': compressor work only; separator heated by the compressor outlet;
cooling water Carbon footprint (gate-to-gate, per kg extract): E_GRID x electricity + E_HEAT x heat
+ E_CO2 x CO2 make-up. Panel A: COM per kg extract vs extraction time for the volumes in V_LIST
('pump + heat pump'). Panel B: carbon footprint per kg extract vs grid carbon intensity at the
cost-optimal extraction time for V_REF.
Produces Fig. 14.3 (figure14.3.pdf).   Requires: numpy, matplotlib.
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

# ============================== SETTINGS (illustrative values) ===============
# extraction
Y_INF   = 0.06                  # extractable fraction [kg extract/kg feed]
TAU     = 1.5                   # time constant of the extraction curve [h]
Q_S     = 15.0                  # specific CO2 flow [kg CO2/(kg feed h)]
RHO_BED = 450.0                 # bed density [kg feed/m3]
T_DEAD  = 1.0                   # unloading, loading, and pressurisation time per batch [h]
H_OP    = 7920.0                # operating hours per year [h]
F_LOSS  = 0.01                  # CO2 make-up per kg of circulated CO2 [-]
# plant and prices
V_REF   = 0.3                   # volume of each of the two extractors in the reference plant [m3]
FCI_REF = 2.0e6                 # fixed capital investment of the reference plant (two extractors) [US$]
V_LIST  = [0.05, 0.3, 1.0]      # extractor volumes of panel A [m3]
COL     = 4.5e5                 # operating labor [US$/yr] (2 operators per shift, 4.5 shifts, 50 kUS$/yr)
P_FEED  = 0.5                   # price of the dried, milled feed [US$/kg]
P_CO2   = 0.2                   # price of CO2 [US$/kg]
P_EL    = 0.12                  # electricity [US$/kWh]
P_HEAT  = 0.05                  # heat from a gas boiler [US$/kWh]
# utilities per kg circulated CO2 from Example 14.2 (P_EXT = 30 MPa, DT_MIN = 10 K) [kJ/kg]
W_PUMP, W_COMP, QH_PUMP, QC_PUMP = 35.3, 140.8, 194.8, 230.1
COP_CH  = 4.0                   # chiller, brine at 268 K -> cooling water [-]
COP_HP  = 3.0                   # heat pump, condenser (268 K) -> separator/heater (328 K) [-]
# emission factors
E_GRID_LIST = np.linspace(0.0, 0.8, 41)   # grid carbon intensity of panel B [kg CO2-eq/kWh]
E_HEAT  = 0.22                  # gas boiler [kg CO2-eq per kWh heat]
E_CO2   = 0.2                   # production and liquefaction of make-up CO2 [kg CO2-eq/kg]
E_GRID_PRINT = [0.0, 0.1, 0.45, 0.8]
T_LIST  = np.linspace(0.25, 8.0, 311)     # extraction times [h]
SAVE_FIG = "figure14.3.pdf"
# ============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
3. Calculate the results
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
cm = 1/2.54
kWh = 3600.0
eh_HP = QH_PUMP/COP_HP
CONF = {'pump + chiller + boiler':     (W_PUMP + QC_PUMP/COP_CH, QH_PUMP),
        'pump + heat pump':            (W_PUMP + eh_HP + (QC_PUMP - (QH_PUMP - eh_HP))/COP_CH, 0.0),
        'compressor, heat-integrated': (W_COMP, 0.0)}           # (electricity, heat) [kJ/kg CO2]
for k, (e, q) in CONF.items():
    print(f"{k:28s}: electricity {e:6.1f} kJ/kg CO2 = {e/kWh*1000:5.1f} Wh/kg CO2, heat {q:6.1f} kJ/kg CO2")

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
4. Define functions
- plant
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

def plant(V, t, conf='pump + heat pump'):
    m_bed = 2*RHO_BED*V
    nb = H_OP/(t + T_DEAD)
    feed = nb*m_bed
    Y = Y_INF*(1 - np.exp(-t/TAU))
    ext = feed*Y            # kg/yr
    co2 = feed*Q_S*t                                                              # circulated CO2 [kg/yr]
    e, q = CONF[conf]
    FCI = FCI_REF*(V/V_REF)**0.6
    CRM = feed*P_FEED + F_LOSS*co2*P_CO2
    CUT = co2*(e*P_EL + q*P_HEAT)/kWh
    COM = 0.280*FCI + 2.73*COL + 1.23*(CUT + CRM)
    parts = dict(FCI=0.280*FCI, COL=2.73*COL, feed=1.23*feed*P_FEED, CO2=1.23*F_LOSS*co2*P_CO2, CUT=1.23*CUT)
    return COM/ext, ext, co2/ext, {k: v/ext for k, v in parts.items()}

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
5. Calculate the results, plot them, and save the figure
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

opt = {}
for V in V_LIST:
    c = np.array([plant(V, t)[0] for t in T_LIST])
    i = np.argmin(c)
    opt[V] = T_LIST[i]
    com, ext, sf, parts = plant(V, T_LIST[i])
    tot = sum(parts.values())
    print(f"\nV = {V} m3: optimal t = {T_LIST[i]:.2f} h, Y = {Y_INF*(1-np.exp(-T_LIST[i]/TAU)):.4f}, "
          f"COM = {com:.1f} US$/kg extract, {ext/1e3:.1f} t extract/yr, {sf:.0f} kg CO2 per kg extract")
    print("   " + ", ".join(f"{k} {100*v/tot:.1f} %" for k, v in parts.items()))
t0 = opt[V_REF]
sf = plant(V_REF, t0)[2]
print(f"\nCarbon footprint at V = {V_REF} m3, t = {t0:.2f} h ({sf:.0f} kg circulated CO2 per kg extract) [kg CO2-eq/kg extract]")
gwp = {}
for k, (e, q) in CONF.items():
    gwp[k] = sf*(E_GRID_LIST*e/kWh + E_HEAT*q/kWh + E_CO2*F_LOSS)
    print(f"{k:28s}: " + ", ".join(f"e_grid {g:.2f}: {sf*(g*e/kWh + E_HEAT*q/kWh + E_CO2*F_LOSS):.2f}" for g in E_GRID_PRINT))
    print(f"{'':28s}  of which CO2 make-up {sf*E_CO2*F_LOSS:.2f}, heat {sf*E_HEAT*q/kWh:.2f}")
for k in CONF:
    print(f"COM with '{k}' at V = {V_REF} m3, t = {t0:.2f} h: {plant(V_REF, t0, k)[0]:.2f} US$/kg extract")

# ---------------- figure
fig, axs = plt.subplots(1, 2, figsize=(19*cm, 7*cm))
ax = axs[0]
for V, col in zip(V_LIST, ['tab:gray', 'k', 'tab:blue']):
    c = np.array([plant(V, t)[0] for t in T_LIST])
    ax.plot(T_LIST, c, color=col, label=f'{V:g} m$^3$ extractors')
    i = np.argmin(c)
    ax.plot(T_LIST[i], c[i], 'o', mfc='white', mec=col, ms=2.5, mew=.5)
ax.set_yscale('log')
ax.set_xlim(0, T_LIST[-1])
ax.set_ylim(30, 800)
yt = [30, 50, 100, 200, 300, 500]
ax.set_yticks(yt)
ax.set_yticklabels([str(v) for v in yt])
ax.minorticks_off()
ax.set_xlabel('extraction time $t$ (h)')
ax.set_ylabel(r'COM (US\$ kg$^{-1}$ extract)')
ax.legend(frameon=False, loc='upper right')
ax.text(-0.15, 0.95, 'A', transform=ax.transAxes, fontweight='bold', fontsize=8)
ax = axs[1]
for (k, g), col, tag in zip(gwp.items(), ['tab:gray', 'tab:blue', 'tab:red'], ['(a)', '(b)', '(c)']):
    ax.plot(E_GRID_LIST, g, color=col, label=f'{tag} {k}')
ax.set_xlim(E_GRID_LIST[0], E_GRID_LIST[-1])
ax.set_ylim(0, None)
ax.set_xlabel(r'grid carbon intensity $e_\mathrm{grid}$ (kg CO$_2$-eq kWh$^{-1}$)')
ax.set_ylabel(r'carbon footprint (kg CO$_2$-eq kg$^{-1}$ extract)')
ax.legend(frameon=False, loc='upper left')
ax.text(-0.15, 0.95, 'B', transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(HERE, SAVE_FIG))
print("saved", SAVE_FIG)
