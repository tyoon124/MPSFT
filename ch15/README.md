# Chapter 15. Regulatory, Safety, and Hazard Mitigation in Supercritical Fluid Processes

This folder contains the Python scripts for the worked examples of Chapter 15 of

> Tae Jun Yoon, *Molecular Physics of Supercritical Fluid Technologies: Fundamental Principles for Industrial Applications* (forthcoming).

| Folder | Example | Figure |
|---|---|---|
| `Example15.1/` | Stored energy of supercritical CO2 and water and the overpressure of a vessel burst | Fig. 15.1 |
| `Example15.2/` | Adiabatic temperature rise and feed upsets in an SCWO reactor | Fig. 15.2 |
| `Example15.3/` | Discharge of supercritical CO2 through a relief nozzle | Fig. 15.3 |
| `Example15.4/` | LOPA and SIL verification for extractor over-pressure | Fig. 15.4 |

None of the examples needs data files.

## Requirements

The scripts were tested with Python 3.10.

```bash
pip install numpy scipy matplotlib CoolProp
```

| Example | Packages |
|---|---|
| 15.1 | NumPy, SciPy, Matplotlib, CoolProp |
| 15.2 | NumPy, SciPy, Matplotlib, CoolProp |
| 15.3 | NumPy, SciPy, Matplotlib, CoolProp |
| 15.4 | NumPy, Matplotlib |

CoolProp provides the properties of CO2 (Span–Wagner equation of state) and water (IAPWS-95).

## How to run

The scripts take no command-line arguments. Edit the settings block at the top of a script if needed, and run it from its own folder:

```bash
cd Example15.1
python Example15.1.py
```

Each script saves its figure (`figure15.X.pdf`) in its own folder. Each example runs in a few seconds.

## Examples

### Example 15.1. Stored energy of supercritical CO2 and water and the overpressure of a vessel burst

- A 1.2 m3 scCO2 extractor (35 MPa, 333 K), a 2 m3 subcritical leaching reactor (4 MPa, 473 K), and a 10 L tubular SCWO reactor (25 MPa, 873 K); dead state 293 K and 1 atm.
- Isentropic expansion energy, closed-system exergy, and the ideal-gas expression; dry-ice fraction of CO2 after isentropic and isenthalpic expansion to 1 atm (solid–vapor state built from the vapor at 220 K with a constant heat capacity and the enthalpy of sublimation).
- TNT equivalence (ground-reflection factor 2) and the Kinney–Graham overpressure correlation.
- Output: `figure15.1.pdf`. The console prints the energies, solid fractions, TNT equivalents, and the distances to 14 and 70 kPa for each vessel, and the flash fraction of the leaching reactor.

### Example 15.2. Adiabatic temperature rise and feed upsets in an SCWO reactor

- Isopropanol in water at 25 and 30 MPa, treated as pure water (IAPWS-95); heat release from Thornton's rule (13.6 kJ per g of O2).
- Outlet temperature versus feed concentration for several inlet temperatures, and the temperature excursion caused by a step of +0.5 wt% versus the normal outlet temperature.
- Output: `figure15.2.pdf`. The console prints the outlet temperatures, the feed concentration needed for 873 K, the excursions, and the highest normal outlet temperature that keeps an upset below 923 K.

### Example 15.3. Discharge of supercritical CO2 through a relief nozzle

- Homogeneous equilibrium model (isentrope from the Span–Wagner equation of state), the omega method (two-point form, API 520), and the ideal-gas formula (heat-capacity ratio 1.29).
- Stagnation pressures of 8–40 MPa at 313 and 333 K; flow areas for 2 kg/s at 35 MPa and 333 K with a discharge coefficient of 0.975.
- Output: `figure15.3.pdf`. The console prints the choked fluxes of the three methods, omega, the critical pressure ratio, and the flow areas.

### Example 15.4. LOPA and SIL verification for extractor over-pressure

- Initiating event frequency 0.1 per year, relief valve (PFD 0.01), occupancy 0.5, tolerable frequency 1e-5 per year.
- Simplified IEC 61508-6 expressions for 1oo1, 1oo2, and 2oo3 architectures (common-cause factor 0.05) versus proof-test interval.
- All failure rates are illustrative.
- Output: `figure15.4.pdf`. The console prints the required PFD and SIL, the PFD of each architecture at 0.5, 1, and 2 years, and the longest proof-test interval that meets the requirement.
