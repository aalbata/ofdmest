"""Time-frequency study: a slot with one to four DM-RS symbols and a moving terminal.

On the NR type 1 grid, slots of 14 symbols carry single-symbol DM-RS at symbol 2 and at the
additional positions of TS 38.211 (none, 11, 7 and 11, or 5, 8 and 11). The terminal moves
at 3, 10 or 30 km/h at a carrier of 3.5 GHz (Clarke-Jakes Doppler). The data symbols are
those from symbol 2 to 13 without DM-RS. Two-step estimators first combine the DM-RS
observations of each pilot tone in time, by averaging or by a Wiener filter designed for
100 Hz, and then interpolate in frequency with a design for the SNR after the time step:
the span rule, the exponential profile with the same delay spread, the prefix-wide design
and the matched design.
The best linear estimator from all pilots of the slot is the reference. Writes
results/timefreq.csv with the mean exact error over the data resource elements.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ofdmest import DelayProfile, WienerFilter, exponential_design, robust_wiener, rule_span
from ofdmest.timefreq import doppler_hz, frequency_terms, nr_slot, optimal_error, time_averaging, time_terms, time_wiener, two_step_error
from common import RESULTS, SNR_DB, grids, site_profiles

LABEL = "NR 20 MHz, DM-RS type 1"
CARRIER_HZ = 3.5e9
SPEEDS_KMH = (3.0, 10.0, 30.0)
DESIGN_DOPPLER_HZ = 100.0
WORKERS = 4


def nist_profiles(grid):
    return {k: v for k, v in site_profiles(grid).items() if k.startswith("NIST")}


def uniform_at(grid, span_s: float, snr_db: float) -> WienerFilter:
    return WienerFilter(DelayProfile.uniform(span_s, grid.sample_period_s), 10.0 ** (-snr_db / 10.0))


def run_cell(task: tuple[int, int]) -> list[dict]:
    """All speeds and SNRs for one profile and one number of DM-RS symbols."""
    profile_index, additional = task
    grid, pilots = grids()[LABEL]
    pname, profile = list(nist_profiles(grid).items())[profile_index]
    slot = nr_slot(30e3, additional)
    data = [t for t in range(slot.pilot_symbols[0], slot.n_symbols) if t not in slot.pilot_symbols]
    M = len(slot.pilot_symbols)
    spread = profile.rms_delay_spread_s
    rows = []
    for speed in SPEEDS_KMH:
        nu = doppler_hz(speed / 3.6, CARRIER_HZ)
        for snr in SNR_DB:
            var = 10.0 ** (-snr / 10.0)
            designs = {}
            avg = time_averaging(slot)
            t_avg = time_terms(avg, slot, nu)
            gain_avg_db = -10.0 * np.log10(float(np.mean(t_avg.n[data])))
            snr_avg = snr + gain_avg_db
            designs["average, span rule at the pilot SNR"] = (uniform_at(grid, rule_span(grid, pilots, spread, snr), snr), t_avg)
            designs["average, span rule at the combined SNR"] = (uniform_at(grid, rule_span(grid, pilots, spread, snr_avg), snr_avg), t_avg)
            designs["average, prefix-wide at the combined SNR"] = (robust_wiener(grid, snr_db=snr_avg), t_avg)
            designs["average, exponential at the combined SNR"] = (exponential_design(grid, spread, snr_avg), t_avg)
            designs["average, matched at the combined SNR"] = (WienerFilter(profile, 10.0 ** (-snr_avg / 10.0)), t_avg)
            wien = time_wiener(slot, DESIGN_DOPPLER_HZ, var)
            t_wien = time_terms(wien, slot, nu)
            snr_wien = snr - 10.0 * np.log10(float(np.mean(t_wien.n[data])))
            designs["time Wiener, span rule at the combined SNR"] = (uniform_at(grid, rule_span(grid, pilots, spread, snr_wien), snr_wien), t_wien)
            designs["time Wiener, exponential at the combined SNR"] = (exponential_design(grid, spread, snr_wien), t_wien)
            designs["time Wiener, matched at the combined SNR"] = (WienerFilter(profile, 10.0 ** (-snr_wien / 10.0)), t_wien)
            best = float(np.mean(optimal_error(grid, pilots, profile, slot, nu, var)[:, data]))
            for name, (freq_design, t_terms) in designs.items():
                A = freq_design.matrix(grid, pilots, None)
                err = two_step_error(frequency_terms(A, grid, pilots, profile), t_terms, var)
                rows.append({"profile": pname, "rms_delay_spread_ns": spread * 1e9, "dmrs_symbols": M, "speed_kmh": speed, "doppler_hz": nu, "snr_db": snr, "design": name, "error": float(np.mean(err[:, data])), "optimal_error": best, "combined_snr_db": snr_avg if name.startswith("average") else snr_wien})
    return rows


def main() -> None:
    t0 = time.perf_counter()
    grid = grids()[LABEL][0]
    tasks = [(p, a) for p in range(len(nist_profiles(grid))) for a in range(4)]
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done, cell_rows in enumerate(pool.map(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            print(f"{done:3d}/{len(tasks)} {cell_rows[0]['profile']:40s} {cell_rows[0]['dmrs_symbols']} DM-RS symbols, elapsed {time.perf_counter()-t0:7.1f} s", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "timefreq.csv", index=False)
    print(f"wrote {RESULTS / 'timefreq.csv'} with {len(rows)} rows")


if __name__ == "__main__":
    main()
