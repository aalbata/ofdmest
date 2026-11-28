"""Cost of truncating the designs at a largest delay that ends before the channel does.

The measured profiles end where their average falls 30 dB below its peak, so a design
truncated at their largest delay sees a channel that indeed ends there. A real channel may
continue below that level. For the seven exponential factory profiles on the NR type 1 and
LTE maps, the exponential design and the span rule are truncated at the delay where the
profile falls 30, 40 or 50 dB below its peak tap, and their exact losses relative to the
matched design, which uses the whole profile, are written to results/truncation.csv for
SNRs from 0 to 30 dB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ofdmest import WienerFilter, exact_error, exponential_design, mean_pilot_spacing_hz, rule_wiener
from common import RESULTS, SNR_DB, grids, site_profiles

GRIDS = ("NR 20 MHz, DM-RS type 1", "LTE 20 MHz, CRS")
CUTS_DB = (30.0, 40.0, 50.0)


def main() -> None:
    rows = []
    all_grids = grids()
    for label in GRIDS:
        grid, pilots = all_grids[label]
        spacing = mean_pilot_spacing_hz(grid, pilots)
        for name, profile in site_profiles(grid).items():
            if "measured" in name:
                continue
            spread = profile.rms_delay_spread_s
            peak = float(profile.powers.max())
            for snr in SNR_DB:
                matched = exact_error(WienerFilter(), grid, pilots, profile, snr).total
                for cut in CUTS_DB:
                    kept = profile.delays_s[profile.powers >= peak * 10.0 ** (-cut / 10.0)]
                    largest = float(kept.max())
                    expo = exact_error(exponential_design(grid, spread, max_delay_s=largest), grid, pilots, profile, snr).total
                    rule = exact_error(rule_wiener(grid, pilots, spread, snr, max_delay_s=largest), grid, pilots, profile, snr).total
                    rows.append({"grid": label, "profile": name, "rms_delay_spread_ns": spread * 1e9, "pilot_spacing_khz": spacing / 1e3, "snr_db": snr,
                                 "cut_db": cut, "largest_delay_ns": largest * 1e9, "profile_end_ns": float(profile.delays_s.max()) * 1e9,
                                 "matched_db": 10 * np.log10(matched), "exponential_truncated_loss_db": 10 * np.log10(expo / matched),
                                 "rule_truncated_loss_db": 10 * np.log10(rule / matched)})
        print(f"{label} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "truncation.csv", index=False)
    print(f"wrote {RESULTS / 'truncation.csv'} with {len(df)} rows")


if __name__ == "__main__":
    main()
