"""Coded link study: block error rate of a convolutionally coded link with each estimator.

For the NR type 1 and LTE grids and the six NIST profiles (the exponential profiles at the
reported delay spreads and the measured profiles), every estimator is applied to the same
2,000 channel, noise and data draws per SNR, with QPSK from 2 to 14 dB and 16-QAM from 7 to
20 dB in steps of 1 dB. The estimators are linear interpolation, the prefix-wide uniform
design, the span-rule design, the design on an exponential profile with the same delay
spread and the matched design, with the perfectly known channel as a reference. The SNR
loss of the link-level measure is stored with each row. Writes results/coded.csv.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ofdmest import LinearInterpolation, WienerFilter, exponential_design, link_quality, robust_wiener, rule_wiener
from ofdmest.coded import simulate_coded
from common import RESULTS, grids, site_profiles

MAPS = ("NR 20 MHz, DM-RS type 1", "LTE 20 MHz, CRS")
SNR_RANGES = {"qpsk": np.arange(2.0, 14.5, 1.0), "16qam": np.arange(7.0, 20.5, 1.0)}
N_CODEWORDS = 2000
SEED = 2027
WORKERS = 4


def nist_profiles(grid):
    return {k: v for k, v in site_profiles(grid).items() if k.startswith("NIST")}


def run_cell(task: tuple[int, int, str]) -> list[dict]:
    """All SNRs of one pilot map, profile and modulation."""
    map_index, profile_index, modulation = task
    label = MAPS[map_index]
    grid, pilots = grids()[label]
    pname, profile = list(nist_profiles(grid).items())[profile_index]
    rows = []
    for snr_index, snr in enumerate(SNR_RANGES[modulation]):
        snr = float(snr)
        ests = [
            LinearInterpolation("constant"),
            robust_wiener(grid, name="Wiener (uniform, prefix-wide)"),
            rule_wiener(grid, pilots, profile.rms_delay_spread_s, snr, name="Wiener (uniform, span rule)"),
            exponential_design(grid, profile.rms_delay_spread_s, name="Wiener (exponential profile)"),
            WienerFilter(),
        ]
        seed = int(np.random.SeedSequence([SEED, map_index, profile_index, 0 if modulation == "qpsk" else 1, snr_index]).generate_state(1)[0])
        results = simulate_coded(ests, grid, pilots, profile, snr, n_codewords=N_CODEWORDS, modulation=modulation, seed=seed)
        losses = {"perfect channel": 0.0}
        for est in ests:
            losses[est.name] = link_quality(est, grid, pilots, profile, snr).snr_loss_db
        for res in results:
            rows.append({
                "grid": label,
                "profile": pname,
                "rms_delay_spread_ns": profile.rms_delay_spread_s * 1e9,
                "modulation": modulation,
                "snr_db": snr,
                "estimator": res.estimator,
                "n_codewords": res.n_codewords,
                "block_errors": res.block_errors,
                "bler": res.bler,
                "ber": res.ber,
                "info_bits": res.info_bits,
                "measure_snr_loss_db": losses[res.estimator],
                "seed": seed,
            })
    return rows


def main() -> None:
    t0 = time.perf_counter()
    n_profiles = {i: len(nist_profiles(grids()[label][0])) for i, label in enumerate(MAPS)}
    tasks = [(m, p, mod) for m in range(len(MAPS)) for p in range(n_profiles[m]) for mod in ("qpsk", "16qam")]
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "2"
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done, cell_rows in enumerate(pool.map(run_cell, tasks), start=1):
            rows.extend(cell_rows)
            first = cell_rows[0]
            print(f"{done:3d}/{len(tasks)} {first['grid']:26s} {first['profile']:40s} {first['modulation']:6s} elapsed {time.perf_counter()-t0:7.1f} s", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "coded.csv", index=False)
    print(f"wrote {RESULTS / 'coded.csv'} with {len(rows)} rows")


if __name__ == "__main__":
    main()
