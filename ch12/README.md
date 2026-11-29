# Chapter 12. Supercritical Water and Hydrothermal Processes

This folder contains the Python scripts for the worked examples of Chapter 12 of

> Tae Jun Yoon, *Molecular Physics of Supercritical Fluid Technologies: Fundamental Principles for Industrial Applications* (forthcoming).

| Folder | Example | Figure |
|---|---|---|
| `Example12.1/` | Water across the pseudocritical line | Fig. 12.1 |
| `Example12.2/` | Born solvation and the pressure sensitivity of ion association | Fig. 12.2 |
| `Example12.3/` | The pseudocritical pinch of an SCWO recuperator | Fig. 12.3 |
| `Example12.4/` | Equilibrium gas composition of glucose SCWG | Fig. 12.4 |

None of the examples needs data files.

## Requirements

The scripts were tested with Python 3.13.

```bash
pip install numpy scipy matplotlib CoolProp iapws==1.5.5 phasepy
```

| Example | Packages |
|---|---|
| 12.1 | NumPy, SciPy, Matplotlib, CoolProp, iapws |
| 12.2 | NumPy, Matplotlib, CoolProp, iapws |
| 12.3 | NumPy, SciPy, Matplotlib, CoolProp |
| 12.4 | NumPy, SciPy, Matplotlib, phasepy |

CoolProp provides the properties of water (IAPWS-95). iapws provides the static dielectric constant (IAPWS R8-97) and the ionic product (IAPWS R11-24). Examples 12.1 and 12.2 call the functions `_Dielectric` and `_Kw` of `iapws._iapws`, which are internal to the package; they were tested with iapws 1.5.5. phasepy provides the Peng–Robinson equation of state.

## How to run

The scripts take no command-line arguments. Edit the settings block at the top of a script if needed, and run it from its own folder:

```bash
cd Example12.1
python Example12.1.py
```

Each script saves its figure (`figure12.X.pdf`) in its own folder. Each example runs in less than about a minute.

## Examples

### Example 12.1. Water across the pseudocritical line

- Density and isobaric heat capacity from IAPWS-95 (CoolProp), static dielectric constant and ionic product (molal scale) from the IAPWS formulations in iapws, along isobars at 23, 25, 30, and 40 MPa between 550 and 800 K.
- The pseudocritical temperature is taken as the maximum of C_p on each isobar.
- Output: `figure12.1.pdf`. The console prints the check values of the IAPWS formulations, the pseudocritical points, and the properties along the 25 MPa isobar.

### Example 12.2. Born solvation and the pressure sensitivity of ion association

- Born solvation free energy and Born volume of association of Na+ + Cl- with the constant Born coefficients of the revised HKF model (Shock and Helgeson 1988) and the IAPWS dielectric constant.
- The pressure derivative of the association constant follows from the reaction volume (Chapter 7).
- Output: `figure12.2.pdf`. The console prints G_s, dV_A, and d log10 K_A / dp along the 25 MPa isobar and the maximum of dV_A at 25, 30, and 40 MPa.

### Example 12.3. The pseudocritical pinch of an SCWO recuperator

- Counter-current feed–effluent recuperator, with both streams treated as pure water (IAPWS-95) at the same pressure and mass flow; reactor outlet 873 K.
- For each minimum approach temperature, the script finds the largest recuperated duty, the preheat temperature, and the heat the oxidation must release, converted to a COD with Thornton's rule (13.6 kJ per g O2).
- Output: `figure12.3.pdf`. The console prints the results at 25 and 30 MPa, together with a fluid of the same mean heat capacity and no pseudocritical peak.

### Example 12.4. Equilibrium gas composition of glucose SCWG

- Chemical equilibrium of glucose with H2O, H2, CO, CO2, and CH4 at 25 MPa (water–gas shift and methanation), with standard Gibbs energies from the NASA polynomials of GRI-Mech 3.0.
- Fugacity coefficients are either set to one or calculated with the Peng–Robinson equation of state (k_ij = 0) and iterated to self-consistency.
- Output: `figure12.4.pdf`. The console prints the yields per mol glucose and the fugacity coefficients at 873 and 973 K.
