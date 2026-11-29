# Chapter 13. Electrochemistry in Sub- and Supercritical Fluids

This folder contains the Python scripts for the worked examples of Chapter 13 of

> Tae Jun Yoon, *Molecular Physics of Supercritical Fluid Technologies: Fundamental Principles for Industrial Applications* (forthcoming).

| Folder | Example | Figure |
|---|---|---|
| `Example13.1/` | Ion association and the conductivity maximum of dilute NaCl | Fig. 13.1 |
| `Example13.2/` | Diffusion-limited currents in hot compressed water | Fig. 13.2 |
| `Example13.3/` | Reversible and thermoneutral voltages in hot compressed water | Fig. 13.3 |
| `Example13.4/` | Pourbaix diagrams of cobalt from ambient to supercritical water | Fig. 13.4 |
| `Example13.5/` | Surface reaction versus product-layer diffusion in hot leaching | Fig. 13.5 |

None of the examples needs data files.

## Requirements

The scripts were tested with Python 3.13 (CoolProp 8.1, iapws 1.5.5, pychnosz 1.5.4).

```bash
pip install numpy scipy matplotlib CoolProp iapws pychnosz
```

| Example | Packages |
|---|---|
| 13.1 | NumPy, SciPy, Matplotlib, CoolProp, iapws |
| 13.2 | NumPy, Matplotlib, CoolProp |
| 13.3 | NumPy, Matplotlib, CoolProp |
| 13.4 | NumPy, Matplotlib, pychnosz |
| 13.5 | NumPy, Matplotlib, CoolProp |

CoolProp provides the properties of water (IAPWS-95, IAPWS 2008 viscosity), H2, and O2. iapws provides the IAPWS formulation of the static dielectric constant of water. pychnosz, the Python version of CHNOSZ, provides the revised HKF model and the OBIGT database.

## How to run

The scripts take no command-line arguments. Edit the settings block at the top of a script if needed, and run it from its own folder:

```bash
cd Example13.1
python Example13.1.py
```

Each script saves its figure (`figure13.X.pdf`) in its own folder. Each runs in under 10 s.

## Examples

### Example 13.1. Ion association and the conductivity maximum of dilute NaCl

- Along the 25 MPa isobar: density and viscosity of water (CoolProp), dielectric constant (iapws), limiting molar conductivity from Walden's rule, and the Fuoss association constant with a contact distance of 0.40 nm.
- The degree of dissociation follows from the association equilibrium with extended Debye–Hückel activity coefficients, and the specific conductance from the Onsager equation at the free-ion concentration, for 0.001, 0.01, and 0.1 mol kg^-1 and for a fully dissociated electrolyte.
- Output: `figure13.1.pdf`. The console prints the properties along the isobar and the temperatures of the conductivity maxima.

### Example 13.2. Diffusion-limited currents in hot compressed water

- Stokes–Einstein diffusion coefficient at constant hydrodynamic radius (D = 1.0×10^-9 m^2 s^-1 at 298 K) at 25 and 30 MPa.
- Diffusion-limited current relative to 298 K for a microdisk electrode (∝ D) and a rotating disk at fixed rotation rate (∝ D^(2/3) ν^(-1/6)), and the absolute microdisk current for r_d = 10 µm and c = 1 mmol L^-1.
- Output: `figure13.2.pdf`.

### Example 13.3. Reversible and thermoneutral voltages in hot compressed water

- E_rev and E_tn of water splitting between 298 and 773 K at 0.1, 5, and 25 MPa, from the standard values at 298.15 K corrected with the real-fluid enthalpies and entropies of water, H2, and O2 (CoolProp).
- The product gases are released either at 0.1 MPa or at the cell pressure; the entropy of mixing of the gases is neglected.
- Output: `figure13.3.pdf`.

### Example 13.4. Pourbaix diagrams of cobalt from ambient to supercritical water

- Co–H2O potential–pH diagrams at 298, 473, and 573 K and 25 MPa, and at 673 K and 40 MPa, for an activity of dissolved Co species of 10^-6.
- Potentials are on the standard hydrogen electrode scale at the same temperature and pressure. The electron is written as 1/2 H2(gas) − H+, so that the hydrogen electrode has E = 0 at every temperature.
- The temperature sweep at 25 MPa stops at 623 K, because the revised HKF model becomes unreliable near the pseudocritical temperature.
- Output: `figure13.4.pdf`. The console prints neutral pH, the pH of the Co2+/CoO boundary, the Co/Co2+ potential, and E°(O2/H2O) along the isobar.

### Example 13.5. Surface reaction versus product-layer diffusion in hot leaching

- Shrinking-core model for LiCoO2 particles (radii 2.5, 5, and 10 µm) in 1 mol L^-1 H2SO4 at 5 MPa, with surface reaction (E_a = 50 kJ mol^-1) and product-layer diffusion (D_e ∝ T/η) in series.
- The rate parameters are illustrative, chosen to give leaching times of the order of an hour near 343 K.
- Output: `figure13.5.pdf`. The console prints the times to 95 % conversion and the share of diffusion.
