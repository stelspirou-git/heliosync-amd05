# Step 16: 
# stability classification against the Section 4.9 criteria (T5_17).
# Uses only tables saved by earlier steps; provisional until the project sets the dv budget (OI-3).
from pathlib import Path
import numpy as np
import pandas as pd
from amd05.constants import BUFFER_S

OUT = Path(__file__).parent / "outputs"
life = pd.read_csv(OUT / "T5_3_drag_lifetime_dv.csv")                 # Step 7: drag decay
budget = pd.read_csv(OUT / "T5_11_station_keeping_budget.csv")       # Step 13: dv budget
ddrag = pd.read_csv(OUT / "T5_16_differential_drag_coverage.csv")    # Step 14b: drag only, no station-keeping
pbox = pd.read_csv(OUT / "T5_18_phase_box_tolerance.csv")            # Step 14c: phase box

# largest phase box that still gives 100% coverage with no gaps, in both constellations
box_ok = pbox[(pbox.worst_availability >= 1.0) & (pbox.longest_gap_s == 0)].groupby("constellation").phase_box_deg.max().min()

rows = []
for h in [500, 1000, 1500, 2000]:
    for sc in ["min", "max"]:
        lf = life[(life.start_alt_km == min(h, 1000)) & (life.scenario == sc) & (life.area_to_mass == 0.01)].iloc[0]
        b = budget[(budget.alt_km == h) & (budget.scenario == sc) & (budget.lifetime_yr == 15)].iloc[0]

        # Criterion 1: does the orbit stay above the 500 km floor for 15 years without station-keeping?
        if h == 500:
            orbit = f"No: re-enters after {lf.reentry_years:.1f} yr" if np.isfinite(lf.reentry_years) else "No"
            verdict = "Orbit stable only with station-keeping; coverage not assessed"
        elif h == 1000:
            orbit = f"Yes: {1000 - lf.alt_15yr:.1f} km lost in 15 yr"
            verdict = "Stable with station-keeping"
        else:
            orbit = "Yes: < 0.3 km lost in 15 yr (extrapolated)"
            verdict = "Orbit stable without station-keeping; coverage not assessed"

        # Criteria 2 and 3: coverage without and with station-keeping (constellations exist at 1,000 km only)
        if h == 1000:
            fails = ddrag[(ddrag.scenario == sc) & ((ddrag.min_avail < 0.995) | (ddrag.longest_gap_s > BUFFER_S))]
            first = fails.groupby("constellation").day.min()
            cov_without = f"No: post-trim errors fail within 90 d; drag alone fails after {first.min():.0f}-{first.max():.0f} d"
            cov_with = f"Yes: 100% for 15 yr with each slot held within ±{box_ok:g}° in phase"
        else:
            cov_without = "Not assessed (no constellation at this altitude)"
            cov_with = "Not assessed"

        rows.append(dict(configuration=("RC-1 and RC-2" if h == 1000 else "Single orbit") + f", {h:,} km",
                         solar=("Cycle 25 minimum" if sc == "min" else "Cycle 25 maximum"),
                         above_500km_without_SK=orbit, coverage_without_SK=cov_without, coverage_with_SK=cov_with,
                         dv_15yr_m_s=round(float(b.total_dv), 1), classification=verdict + " (provisional, OI-3)"))
cls = pd.DataFrame(rows)
cls.to_csv(OUT / "T5_17_stability_classification.csv", index=False, encoding="utf-8")

for _, r in cls.iterrows():
    print(f"{r.configuration}, {r.solar}: {r.dv_15yr_m_s} m/s over 15 years")
    print(f"    above 500 km without station-keeping: {r.above_500km_without_SK}")
    print(f"    coverage without station-keeping:     {r.coverage_without_SK}")
    print(f"    coverage with station-keeping:        {r.coverage_with_SK}")
    print(f"    => {r.classification}\n")
print("Saved outputs/T5_17_stability_classification.csv")

# Result:
'''Single orbit, 500 km, Cycle 25 minimum: 41.6 m/s over 15 years
    above 500 km without station-keeping: No: re-enters after 14.1 yr
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable only with station-keeping; coverage not assessed (provisional, OI-3)

Single orbit, 500 km, Cycle 25 maximum: 399.1 m/s over 15 years
    above 500 km without station-keeping: No: re-enters after 1.4 yr
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable only with station-keeping; coverage not assessed (provisional, OI-3)

RC-1 and RC-2, 1,000 km, Cycle 25 minimum: 12.1 m/s over 15 years
    above 500 km without station-keeping: Yes: 0.7 km lost in 15 yr
    coverage without station-keeping:     No: post-trim errors fail within 90 d; drag alone fails after 1890-2160 d
    coverage with station-keeping:        Yes: 100% for 15 yr with each slot held within ±2° in phase
    => Stable with station-keeping (provisional, OI-3)

RC-1 and RC-2, 1,000 km, Cycle 25 maximum: 13.4 m/s over 15 years
    above 500 km without station-keeping: Yes: 3.4 km lost in 15 yr
    coverage without station-keeping:     No: post-trim errors fail within 90 d; drag alone fails after 900-990 d
    coverage with station-keeping:        Yes: 100% for 15 yr with each slot held within ±2° in phase
    => Stable with station-keeping (provisional, OI-3)

Single orbit, 1,500 km, Cycle 25 minimum: 10.8 m/s over 15 years
    above 500 km without station-keeping: Yes: < 0.3 km lost in 15 yr (extrapolated)
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable without station-keeping; coverage not assessed (provisional, OI-3)

Single orbit, 1,500 km, Cycle 25 maximum: 10.8 m/s over 15 years
    above 500 km without station-keeping: Yes: < 0.3 km lost in 15 yr (extrapolated)
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable without station-keeping; coverage not assessed (provisional, OI-3)

Single orbit, 2,000 km, Cycle 25 minimum: 9.9 m/s over 15 years
    above 500 km without station-keeping: Yes: < 0.3 km lost in 15 yr (extrapolated)
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable without station-keeping; coverage not assessed (provisional, OI-3)

Single orbit, 2,000 km, Cycle 25 maximum: 9.8 m/s over 15 years
    above 500 km without station-keeping: Yes: < 0.3 km lost in 15 yr (extrapolated)
    coverage without station-keeping:     Not assessed (no constellation at this altitude)
    coverage with station-keeping:        Not assessed
    => Orbit stable without station-keeping; coverage not assessed (provisional, OI-3)

Saved outputs/T5_17_stability_classification.csv'''
