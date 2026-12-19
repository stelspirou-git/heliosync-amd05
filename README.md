# HELIOSYNC AMD-05: Orbital perturbations and long-term stability

Code behind Section 5 (Results) of work package AMD-05. It models the long-term behaviour of the
infrastructure and customer orbits under J2/J3 gravity and atmospheric drag, the effect of injection
errors, line-of-sight visibility, and the coverage of two reference constellations (RC-1, RC-2) at 1,000 km.

Epoch 1 Jan 2027 00:00 UTC. Units inside the code: km, s, rad.

## Setup

Python 3.12 or newer.

```
python -m venv venv
venv\Scripts\activate            (Windows; on macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Layout

- `amd05/`: the model, written once and used by every script
  - `constants.py`: physical constants and the Section 3 assumptions (A1-A10)
  - `secular.py`: secular J2 rates, frozen eccentricity, sun-synchronous inclination, plane angle, T_syn, T_ph
  - `propagate.py`: numerical propagators: Cartesian J2/J3 (DOP853) and modified equinoctial elements (0/180 deg)
  - `atmosphere.py`: NRLMSISE-00 density (pymsis 0.13.0) and orbit-averaged density tables
  - `drag.py`: drag decay, lifetime, make-up dv, differential drag
  - `geometry.py`: line of sight (100 km grazing, 6,000 km range) and gap detection
  - `montecarlo.py`: injection-error sampling and mean-element propagation of many orbits
  - `coverage.py`: Walker constellations and coverage of customer orbits
  - `plotting.py`: shared figure style
- `check_*.py`: tests of one module (verification tests V1-V7)
- `run_*.py`: scripts that produce the report's tables and figures
- `outputs/`: tables (`T5_*.csv`), figures (`Fig5_*.png`) and intermediate results

## Running order

Each script reads only what earlier scripts saved in `outputs/`. Times are for a laptop.

| Step | Script | Produces | Time |
|---|---|---|---|
| 2 | `check_02_secular.py` | secular-rate checks | seconds |
| 3 | `run_03_pairwise_drift.py` | T5_1, T5_2 | seconds |
| 4 | `run_04_figure1.py` | Figure 1 | seconds |
| 5 | `check_05_propagator.py` | V1-V3 | ~5 s |
| 6 | `check_06_atmosphere.py`, `run_06_density_tables.py` | density tables | ~6 min |
| 7 | `check_07_drag.py`, `run_07_drag.py`, `run_07_figure2.py` | V4, T5_3-T5_5, Figure 2 | seconds |
| 8 | `check_08_equinoctial.py`, `run_08_frozen_orbit.py` | V5, V6 | ~2 min |
| 9 | `check_09_line_of_sight.py`, `run_09_verification_table.py`, `run_09_pairwise_visibility.py`, `run_09_figure4.py` | V7, T5_0, T5_7, T5_8, Figure 4 | ~1 min |
| 10 | `run_10_injection_mc.py`, `run_10_figure3.py` | T5_6, Figure 3 | seconds |
| 11 | `run_11_size_constellations.py` | RC-1 = 21/3/1, RC-2 = 27/3/1 | a few min |

Steps 12-16 (15-year constellation coverage, mitigation and dv budget, tolerances, numerical checks,
classification) are in progress.

## Status

All tables and figures produced so far match the values in Section 5. Classification is provisional
pending the project dv budget (OI-3).

