# Chapter 14. Process Integration, Economic Metrics, and Sustainability Footprints

This folder contains the Python scripts for the worked examples of Chapter 14 of

> Tae Jun Yoon, *Molecular Physics of Supercritical Fluid Technologies: Fundamental Principles for Industrial Applications* (forthcoming).

| Folder | Example | Figure |
|---|---|---|
| `Example14.1/` | Energy balance of the CO2 solvent loop | Fig. 14.1 |
| `Example14.2/` | Heat integration and exergy destruction in the solvent loop | Fig. 14.2 |
| `Example14.3/` | Cost of manufacturing and carbon footprint of a batch extraction plant | Fig. 14.3 |

None of the examples needs data files.

## Requirements

The scripts were tested with Python 3.10.

```bash
pip install numpy matplotlib CoolProp
```

| Example | Packages |
|---|---|
| 14.1 | NumPy, Matplotlib, CoolProp |
| 14.2 | NumPy, Matplotlib, CoolProp |
| 14.3 | NumPy, Matplotlib |

CoolProp provides the properties of CO2 (Span–Wagner equation of state).

## How to run

The scripts take no command-line arguments. Edit the settings block at the top of a script if needed, and run it from its own folder:

```bash
cd Example14.1
python Example14.1.py
```

Each script saves its figure (`figure14.X.pdf`) in its own folder. Each example runs in a few seconds.

## Examples

### Example 14.1. Energy balance of the CO2 solvent loop

- Extraction at 313 K and 10–40 MPa, separation at 5 MPa and 318 K; pump cycle (condensation and subcooling to 278 K, pump efficiency 0.75) and compressor cycle (single stage, efficiency 0.75), per kg of circulated CO2.
- The compressor work is also estimated with the ideal-gas formula (heat-capacity ratio 1.29).
- Output: `figure14.1.pdf`. The console prints the shaft work and the heat duties of both cycles at each extraction pressure, the compressibility factor at the compressor inlet, and the vapor quality after the valve at 30 MPa.

### Example 14.2. Heat integration and exergy destruction in the solvent loop

- Problem-table algorithm (minimum approach temperature 10 K, 0.1 K grid) for both cycles at 30 MPa.
- Exergy destruction in each unit without heat integration (dead state 298.15 K; hot water at 353 K, brine at 268 K, cooling water at 298.15 K).
- Output: `figure14.2.pdf`. The console prints the minimum hot and cold utilities and the exergy destroyed in each unit.

### Example 14.3. Cost of manufacturing and carbon footprint of a batch extraction plant

- Two extractors in parallel at 30 MPa; single-exponential extraction curve; cost of manufacturing from the factored method of Turton et al., with the fixed capital investment scaled by the six-tenths rule.
- The utilities per kg of circulated CO2 for the three configurations (pump cycle with chiller and boiler, pump cycle with heat pump, heat-integrated compressor cycle) are taken from Example 14.2 and set in the settings block.
- All costs, prices, and emission factors are illustrative.
- Output: `figure14.3.pdf`. The console prints the cost-optimal extraction time and the cost breakdown for each extractor volume, and the carbon footprint of each configuration versus the grid carbon intensity.
