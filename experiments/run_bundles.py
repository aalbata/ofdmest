"""Precoding bundles of the NR downlink: interpolation within 2 or 4 resource blocks.

A UE may assume the same precoding only within a precoding resource block group of 2 or 4
resource blocks unless wideband bundling is configured (TS 38.214, clause 5.1.2.3), so its
frequency interpolation is confined to 24 or 48 subcarriers. For the NR type 1 map at
30 kHz restricted to such a bundle, the ten factory profiles and SNRs from 0 to 30 dB, the
exact errors of linear interpolation, the prefix-wide design, the span rule, the exponential
design with the same delay spread, the best uniform width found by search and the matched
design are written to results/bundles.csv, together with the matched error over the whole
band for comparison.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ofdmest import LinearInterpolation, OfdmGrid, WienerFilter, best_uniform_span, exact_error, exponential_design, nr_dmrs_type1, robust_wiener, rule_wiener
from common import NR_CP_30KHZ, RESULTS, SNR_DB, grids, site_profiles

BUNDLES = (2, 4)


def main() -> None:
    full_grid, full_pilots = grids()["NR 20 MHz, DM-RS type 1"]
    rows = []
    for rbs in BUNDLES:
        grid = OfdmGrid(12 * rbs, 30e3, fft_size=1024, cp_duration_s=NR_CP_30KHZ)
        pilots = nr_dmrs_type1(rbs)
        for pname, profile in site_profiles(grid).items():
            full_profile = site_profiles(full_grid)[pname]
            spread = profile.rms_delay_spread_s
            for snr in SNR_DB:
                matched = exact_error(WienerFilter(), grid, pilots, profile, snr).total
                _, best = best_uniform_span(grid, pilots, profile, snr)
                designs = {
                    "linear": LinearInterpolation("constant"),
                    "prefix_wide": robust_wiener(grid),
                    "span_rule": rule_wiener(grid, pilots, spread, snr),
                    "exponential": exponential_design(grid, spread),
                }
                row = {"resource_blocks": rbs, "band_mhz": grid.n_active * grid.spacing_hz / 1e6, "profile": pname, "rms_delay_spread_ns": spread * 1e9, "snr_db": snr,
                       "matched_db": 10 * np.log10(matched), "full_band_matched_db": exact_error(WienerFilter(), full_grid, full_pilots, full_profile, snr).total_db,
                       "best_uniform_loss_db": 10 * np.log10(best / matched)}
                for key, est in designs.items():
                    row[f"{key}_loss_db"] = 10 * np.log10(exact_error(est, grid, pilots, profile, snr).total / matched)
                rows.append(row)
        print(f"{rbs} resource blocks done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "bundles.csv", index=False)
    print(f"wrote {RESULTS / 'bundles.csv'} with {len(df)} rows")


if __name__ == "__main__":
    main()
