"""Designs configured from the pilots of earlier symbols.

For the NR type 1 and LTE grids, the ten factory profiles, SNRs of 5, 15 and 25 dB and
M = 1, 4, 16, 64 or 256 earlier OFDM symbols with independent channel realisations, every
trial draws the pilot observations of the M symbols and builds five designs from them: the
span-rule Wiener filter and the Wiener filter on an exponential profile, both with the delay
spread and SNR estimated from the pilot correlation, a Wiener filter on the cell powers
estimated in the delay domain, the same with only the cells above the noise, and the
transform-domain estimator that keeps the taps above the noise. The exact error of each design is computed
at the true statistics. Writes results/adaptive.csv (one row per trial) and
results/adaptive_reference.csv (the designs that need no estimate).
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ofdmest import LinearInterpolation, OperatingPoint, WienerFilter, error_from_matrix, exponential_design, noise_variance_from_snr, robust_wiener, rule_wiener
from ofdmest.adaptive import estimate_delay_profile, estimate_spread_and_snr, estimated_profile_wiener, self_configured_exponential_wiener, self_configured_rule_wiener, significant_tap_estimator
from ofdmest.estimators import DftInterpolation
from ofdmest.simulate import pilot_observations
from common import RESULTS, grids, site_profiles

MAPS = ("NR 20 MHz, DM-RS type 1", "LTE 20 MHz, CRS")
SNRS = (5.0, 15.0, 25.0)
SYMBOLS = (1, 4, 16, 64, 256)
TRIALS = 100
SEED = 2026
WORKERS = 4


def _total(A, grid, pilots, point) -> float:
    bias, noise = error_from_matrix(A, grid, pilots, point)
    return float(np.mean(bias + noise))


def run_cell(task: tuple[int, int, int]) -> tuple[list[dict], dict]:
    """All trials of one pilot map, profile and SNR."""
    map_index, profile_index, snr_index = task
    label = MAPS[map_index]
    grid, pilots = grids()[label]
    pname, profile = list(site_profiles(grid).items())[profile_index]
    snr = SNRS[snr_index]
    point = OperatingPoint(profile, noise_variance_from_snr(snr, grid.n_subcarriers))
    reference = {
        "grid": label,
        "profile": pname,
        "rms_delay_spread_ns": profile.rms_delay_spread_s * 1e9,
        "snr_db": snr,
        "matched": _total(WienerFilter().matrix(grid, pilots, point), grid, pilots, point),
        "rule_true_statistics": _total(rule_wiener(grid, pilots, profile.rms_delay_spread_s, snr).matrix(grid, pilots, point), grid, pilots, point),
        "exponential_true_statistics": _total(exponential_design(grid, profile.rms_delay_spread_s).matrix(grid, pilots, point), grid, pilots, point),
        "prefix_wide": _total(robust_wiener(grid).matrix(grid, pilots, point), grid, pilots, point),
        "linear": _total(LinearInterpolation("constant").matrix(grid, pilots, point), grid, pilots, point),
        "dft_prefix_window": _total(DftInterpolation().matrix(grid, pilots, point), grid, pilots, point),
    }
    rule_cache: dict[tuple[int, float], float] = {}
    dft_cache: dict[tuple[int, ...], float] = {}
    rows = []
    for m_index, n_symbols in enumerate(SYMBOLS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, map_index, profile_index, snr_index, m_index]))
        for trial in range(TRIALS):
            Y = pilot_observations(grid, pilots, profile, snr, n_symbols, rng)
            stats = estimate_spread_and_snr(Y, grid, pilots)
            rule = self_configured_rule_wiener(grid, pilots, stats)
            key = (rule.design_profile.n_taps, float(rule.design_noise_variance))
            if key not in rule_cache:
                rule_cache[key] = _total(rule.matrix(grid, pilots, point), grid, pilots, point)
            exponential = self_configured_exponential_wiener(grid, pilots, stats)
            cells = estimate_delay_profile(Y, grid, pilots, stats.noise_variance)
            profile_design = estimated_profile_wiener(cells)
            significant_design = estimated_profile_wiener(cells, significant_only=True)
            taps_design = significant_tap_estimator(cells)
            taps_key = tuple(int(t) for t in taps_design.taps)
            if taps_key not in dft_cache:
                dft_cache[taps_key] = _total(taps_design.matrix(grid, pilots, point), grid, pilots, point)
            rows.append({
                "grid": label,
                "profile": pname,
                "rms_delay_spread_ns": profile.rms_delay_spread_s * 1e9,
                "snr_db": snr,
                "n_symbols": n_symbols,
                "trial": trial,
                "estimated_spread_ns": stats.rms_delay_spread_s * 1e9,
                "estimated_snr_db": stats.snr_db,
                "rule_taps": key[0],
                "rule_design_snr_db": -10.0 * np.log10(key[1]),
                "selected_taps": len(taps_key),
                "rule_estimated": rule_cache[key],
                "exponential_estimated": _total(exponential.matrix(grid, pilots, point), grid, pilots, point),
                "profile_estimated": _total(profile_design.matrix(grid, pilots, point), grid, pilots, point),
                "profile_significant": _total(significant_design.matrix(grid, pilots, point), grid, pilots, point),
                "significant_taps": dft_cache[taps_key],
            })
    return rows, reference


def main() -> None:
    t0 = time.perf_counter()
    n_profiles = {i: len(site_profiles(grids()[label][0])) for i, label in enumerate(MAPS)}
    tasks = [(m, p, s) for m in range(len(MAPS)) for p in range(n_profiles[m]) for s in range(len(SNRS))]
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    rows, references = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done, (cell_rows, reference) in enumerate(pool.map(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            references.append(reference)
            print(f"{done:3d}/{len(tasks)} {reference['grid']:26s} {reference['profile']:40s} {reference['snr_db']:4.0f} dB, elapsed {time.perf_counter()-t0:7.1f} s", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "adaptive.csv", index=False)
    pd.DataFrame(references).to_csv(RESULTS / "adaptive_reference.csv", index=False)
    print(f"wrote {RESULTS / 'adaptive.csv'} with {len(rows)} rows")


if __name__ == "__main__":
    main()
