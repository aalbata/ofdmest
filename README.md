# Wiener channel estimators designed from the delay spread, with exact error analysis

Repository: <https://github.com/aalbata/ofdmest>

Browser application: <https://aalbata.github.io/ofdmest/>

Authors: Ali Al Bataineh and Lakshmana Kumar Ramasamy, Computer Information Science Division,
Higher Colleges of Technology, Abu Dhabi, United Arab Emirates.

This repository holds the `ofdmest` library and the scripts, result files and figures of a
study of pilot-aided OFDM channel estimation in factory channels. The study analyses in
closed form the Wiener filters that can be designed from two numbers, the RMS delay spread
and the SNR: a filter designed on an exponential profile, and a filter designed on a uniform
profile whose width follows a closed-form span rule. It evaluates both with the library on
the 5G NR, LTE and DVB-T2 pilot maps and on measured factory channels, and recommends the
exponential design; a truncation at the largest delay of the channel helps only when that
delay is known down to the noise level of the design. It
also shows how a receiver can estimate the delay spread and the SNR from its own pilots,
carries the designs over to slots with several pilot symbols and to the precoding bundles of
the NR downlink, and checks a link-level measure of the estimation error on a
convolutionally coded link. A browser application gives the main computations to users who
do not program.

A pilot-aided OFDM receiver turns a few pilot measurements into a channel estimate for every
subcarrier. The standards fix the pilot positions; the estimator (nearest pilot, linear or
spline interpolation, a transform-domain estimator, or a Wiener filter built on an assumed
delay profile) is the designer's choice. Every one of these is a linear map from the pilot
observations to the estimate, so its expected error follows exactly from the pilot map, the
second-order channel statistics and the noise level on each subcarrier. The library computes that
error and the link-level measures that follow from it, and builds the Wiener filters from
the RMS delay spread. The study applies it at the delay spreads measured by NIST in three
factory halls, on profiles measured in the same halls, and at the delay spreads of the 3GPP
indoor factory model.

## Layout

| Path | Content |
|---|---|
| `ofdmest/` | The library (installable package, tests, package README) |
| `app/` | The browser application (page, bridge to the library, check scripts) |
| `index.html` | Forwards to `app/` when the repository is served as a website |
| `experiments/` | Scripts that produced every result file, figure and table of the paper |
| `results/` | Result files written by the experiment scripts (CSV) |
| `figures/` | Figures of the paper (PDF and PNG), produced by `experiments/make_figures.py`; the screenshot of the application is captured by `app/check/check_page.mjs` |
| `tables/` | Tables and inline numbers of the paper (LaTeX), produced by `experiments/make_tables.py` |
| `reproduce.py` | Regenerates figures and tables from the shipped results, or everything from scratch with `--full` |

## Installation and reproduction

Tested on Windows 11 with Python 3.12.10. From the repository root:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e ofdmest
python -m pytest ofdmest/tests -q
python reproduce.py
```

`python reproduce.py` rebuilds the figures and the paper's tables and inline numbers from
the shipped result files in under a minute. `python reproduce.py --full` reruns every
experiment first; it took about two hours on a laptop with an Intel Core Ultra 7 155U
processor and writes the result files anew. With their recorded random-number seeds and the
numbers of linear-algebra threads that `reproduce.py` and the experiment scripts fix,
repeated runs on the same machine and library versions give identical result files, except
`results/cost.csv` and the `ga_seconds` column of `results/pilot_maps.csv`, whose measured
run times depend on the machine. On other processors, rounding in the linear-algebra library
can change the last digits of the results.

## Browser application

<https://aalbata.github.io/ofdmest/> runs the library in a web browser. Nothing is installed
and no programming is needed. Choose a pilot map (5G NR, LTE, DVB-T2, a 64-subcarrier link or
a custom grid), give the delay profile of the channel (an RMS delay spread, the size of a
hall for the 3GPP indoor factory model, one of the three measured NIST profiles, or a CSV
file with your own profile) and a list of SNR values. The page returns

- the width of the uniform design profile from the span rule, in taps and in nanoseconds (the
  number of taps times the sample period), and the error above the matched design of the
  span-rule design and of the exponential design;
- for each estimator the exact error, the error above the matched design, the SNR
  loss, the achievable rate and the multiplications per symbol;
- charts of the error and of the SNR loss against SNR, and a CSV file with all results.

Optional settings give the two designs a delay spread different from that of the profile,
truncate them at the largest delay of the profile, and search the uniform width with the
smallest exact error.

Every value is computed by the `ofdmest` package itself, which the page runs in Pyodide
314.0.8, a WebAssembly build of Python 3.14.2 with NumPy 2.4.6 and SciPy 1.18.0. These
versions differ from the ones pinned for the desktop package. The page loads Pyodide from
cdn.jsdelivr.net and the package source from this repository. The computation runs in the
browser tab, so what is entered or chosen, including a profile file, stays on the user's
computer. The delays of a profile file are counted from its first arrival. The
results are exact values from second-order statistics; nothing is simulated or precomputed.
The 20 MHz LTE map took about 6 seconds per SNR value in Microsoft Edge on a laptop with
an Intel Core Ultra 7 155U processor. The run time grows with the number of pilots and
subcarriers, and the width search takes several times longer.

To serve the page from a local copy, run `python -m http.server 8000` in the repository
root and open <http://localhost:8000/>.

The agreement of the page with the desktop library is checked by the scripts in
`app/check`. `make_reference.py` computes seven requests with the library under CPython
3.12.10, and `check_page.mjs` replays them in the Python runtime of the page in a
Chromium-based browser and writes `results/app_check.json`. In the recorded run (Microsoft Edge 158 on Windows 11) the
406 numbers compared differ by at most 1.5e-11. The same script captured
`figures/app_screenshot.png`.

## Results

Error of four estimators at the factory profiles, from `results/regime.csv` (normalized mean
squared error of the channel estimate in dB, lower is better; 20 MHz LTE grid, cell-specific
reference signals, 15 dB SNR, exponential profiles with the NIST delay spreads, on which the
exponential design is the matched design):

| Profile | Wiener, exponential profile (matched here) | Wiener, span rule | Wiener, prefix-wide | Linear interpolation |
|---|---|---|---|---|
| Steam plant, 36 ns | -29.1 | -28.7 | -18.3 | -16.7 |
| Machine shop, 74 ns | -26.8 | -26.3 | -18.4 | -16.7 |
| Automotive plant, 132 ns | -24.9 | -24.3 | -18.4 | -16.7 |

Loss of the designs from the delay spread relative to the matched design, from
`results/span.csv` (dB, median / maximum over the profiles and seven SNRs from 0 to 30 dB):

| Map and profiles | Cases | Uniform, best width (exact search) | Uniform, span rule | Exponential profile | Uniform, eight times the delay spread | Prefix-wide |
|---|---|---|---|---|---|---|
| NR type 1, seven exponential profiles | 49 | 0.5 / 0.7 | 0.5 / 0.7 | 0.0 / 0.0 | 1.1 / 5.4 | 6.5 / 9.4 |
| NR type 2, seven exponential profiles | 49 | 0.5 / 0.7 | 0.5 / 0.8 | 0.0 / 0.0 | 1.2 / 4.3 | 6.8 / 9.5 |
| LTE, seven exponential profiles | 49 | 0.5 / 0.7 | 0.5 / 0.8 | 0.0 / 0.0 | 1.2 / 4.1 | 9.4 / 11.9 |
| NR and LTE, three measured profiles | 63 | 0.5 / 1.4 | 1.1 / 2.7 | 0.5 / 2.3 | 1.2 / 2.3 | 6.9 / 10.3 |
| DVB-T2 window, four maps, exponential profiles | 196 | 0.2 / 0.8 | 0.3 / 0.8 | 0.0 / 0.0 | 0.6 / 1.8 | 17.2 / 22.9 |
| DVB-T2 window, four maps, measured profiles | 84 | 0.1 / 0.3 | 0.2 / 0.9 | 0.2 / 0.7 | 0.8 / 1.5 | 16.2 / 22.0 |
| 64-subcarrier link, exponential profiles | 49 | 0.5 / 0.8 | 0.8 / 2.1 | 0.0 / 0.0 | 3.4 / 17.8 | 11.8 / 28.5 |
| 64-subcarrier link, measured profiles | 21 | 1.3 / 11.4 | 2.1 / 12.0 | 1.1 / 11.8 | 4.7 / 16.7 | 6.3 / 20.9 |

On the exponential profiles the exponential design is the matched design. On the three
measured profiles the exponential design loses less than the span rule in all 63 cases. Both designs lose more above 15 dB SNR, because the measured
profiles end about six to seven delay spreads after the first arrival; truncated at the largest measured delay the exponential design loses at most 1.8 dB and the span rule at most 1.4 dB. Which truncated design
loses less depends on the SNR. In those cases up to 15 dB SNR the truncated exponential design loses at most 0.4 dB against 1.0 dB for the truncated span rule, and above 15 dB 1.8 dB against 1.4 dB. With the smaller delay spreads that NIST
reports for the sites, computed over the samples within 15 dB of the peak, the span rule loses up to 5.4 dB at the steam plant and the exponential design up to 3.1 dB, or 3.8 dB when it is truncated at the largest delay
(`results/spread_choice.csv`), so the truncation should be used with the delay spread of the
whole profile. The largest delay of the measured profiles is the 30 dB cut of their processing.
On the seven exponential factory profiles, whose tails continue, truncating the exponential design where an exponential profile is 30 dB below its peak costs up to 1.3 dB at 15 dB SNR and 9.4 dB at 30 dB, a cut 40 dB below the peak up to 2.7 dB and a cut 50 dB below at most 0.23 dB
(`results/truncation.csv`). A truncation helps only when the largest delay is known down to
the noise level of the design. On the 64-subcarrier link the pilot comb does not resolve most profiles, and
the exact error of the tool should decide. The term `1/B` of the span rule is an approximate
correction for the finite band, set on part of the cases.

Designs built from a wrong delay spread over a sweep of exponential channels, from
`results/mismatch.csv` (median / maximum loss relative to the matched design in dB). In
those cases half the delay spread costs the exponential design 4.8 / 10.1 dB and the span rule 6.5 / 19.1 dB, twice the delay spread 1.4 / 2.1 and 2.1 / 2.8 dB.

Precoding bundles of the NR downlink, from `results/bundles.csv` (NR type 1 map restricted
to the bundle, ten factory profiles, SNRs from 0 to 30 dB; loss relative to the matched
design within the bundle in dB, median / maximum, and the median penalty of the matched
design within the bundle against the whole band):

| Bundle | Exponential profile | Span rule | Uniform, best width | Prefix-wide | Linear | Matched, bundle against whole band |
|---|---|---|---|---|---|---|
| 2 resource blocks (0.72 MHz) | 0.0 / 0.2 | 0.3 / 1.0 | 0.1 / 0.3 | 4.3 / 6.0 | 7.2 / 10.0 | 5.3 |
| 4 resource blocks (1.44 MHz) | 0.0 / 0.5 | 0.3 / 0.8 | 0.2 / 0.4 | 4.9 / 7.0 | 9.1 / 12.2 | 3.5 |

Maxima quoted in this file are rounded upward, so that every bound stated holds for the
unrounded values; other numbers are rounded to the nearest digit.

SNR loss that the estimation error costs relative to a perfectly known channel, from
`results/rate.csv` (LTE grid, automotive-plant profile, 15 dB SNR) is nearest pilot 3.1 dB, linear interpolation 2.3 dB, prefix-wide design 1.7 dB, span-rule design 0.49 dB, matched design (here also the exponential design) 0.44 dB.

Exact error against Monte Carlo (`results/validation.csv`) in 408 cases, 96.3 percent of the exact values inside the 95 percent interval of the simulation, largest relative deviation 2.3 percent.

Designs configured from the pilots of `M` earlier symbols with independent fading, from
`results/adaptive.csv` (loss relative to the matched design in dB, error averaged over 100 trials per case,
median / maximum over the ten profiles on the NR type 1 and LTE maps and SNRs of 5, 15 and
25 dB):

| Design | M = 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| Span rule, delay spread and SNR from the pilot correlation | 9.2 / 24.2 | 2.3 / 16.1 | 0.8 / 4.6 | 0.6 / 4.3 | 0.6 / 3.8 |
| Exponential design, delay spread and SNR from the pilot correlation | 7.7 / 23.7 | 1.3 / 11.2 | 0.2 / 4.1 | 0.1 / 3.6 | 0.0 / 3.2 |
| Wiener filter on the estimated delay profile | 3.4 / 6.2 | 2.4 / 6.7 | 1.8 / 6.9 | 1.7 / 6.9 | 1.7 / 6.9 |
| Wiener filter on the significant estimated cells | 3.4 / 6.1 | 1.6 / 6.5 | 1.4 / 6.7 | 1.2 / 6.8 | 1.2 / 6.7 |
| Transform-domain estimator with the significant taps | 13.5 / 26.5 | 13.3 / 26.5 | 13.3 / 26.5 | 13.2 / 26.5 | 13.2 / 26.5 |

With the true delay spread and SNR the exponential design loses 0.0 / 1.7 dB, the span rule 0.5 / 2.2 dB and the prefix-wide design 7.5 / 11.9 dB in the same cases.

Slots with two to four DM-RS symbols on the NR type 1 grid, from `results/timefreq.csv`
(loss relative to the best linear estimator from all pilots of the slot in dB, median /
maximum over the six NIST profiles and SNRs from 0 to 30 dB, carrier 3.5 GHz):

| Time step, frequency design | 3 km/h | 10 km/h | 30 km/h |
|---|---|---|---|
| Averaging, span rule at the SNR of one pilot symbol | 1.4 / 6.5 | 2.2 / 14.0 | 6.7 / 22.6 |
| Averaging, span rule at the SNR after averaging | 0.9 / 5.9 | 2.0 / 14.0 | 6.7 / 22.6 |
| Averaging, exponential design at the SNR after averaging | 0.4 / 5.9 | 1.6 / 14.0 | 6.6 / 22.6 |
| Averaging, prefix-wide design | 5.1 / 9.0 | 6.5 / 14.3 | 8.4 / 22.7 |
| Averaging, matched design | 0.0 / 5.2 | 1.2 / 14.0 | 6.6 / 22.6 |
| Time Wiener filter for 100 Hz, span rule | 1.1 / 4.7 | 1.3 / 4.0 | 3.6 / 7.9 |
| Time Wiener filter for 100 Hz, exponential design | 0.6 / 4.4 | 0.9 / 3.8 | 3.3 / 7.8 |
| Time Wiener filter for 100 Hz, matched design | 0.2 / 2.2 | 0.6 / 2.2 | 2.9 / 7.8 |

Coded link at a block error rate of 10 percent, from `results/coded.csv` and
`results/coded_summary.csv` (rate-1/2 convolutional code of constraint length 7, QPSK and
16-QAM, one codeword per OFDM symbol, NR type 1 and LTE maps, six NIST profiles). There
the exponential design gains 1.8 to 3.0 dB over linear interpolation and 0.3 to 1.8 dB over the prefix-wide design, the span rule 1.7 to 2.9 dB over linear interpolation, and the SNR loss of the link-level measure differs from the loss of the coded link by at most 0.8 dB.

## Measured factory profiles

`results/nist_profiles/` holds the average power-delay profiles derived from the public NIST
industrial wireless channel-sounder measurements (doi:10.18434/T44S3N), one run per site at
2.245 GHz with vertical polarization, produced by `experiments/process_nist.py` from the
original MATLAB 7.3 files (1.5 to 5.8 GB each, not shipped). Reproducing those files needs
the `h5py` package (version 3.16.0 was used) and the three NIST files named in
`results/nist_profiles/README.md`; everything else in the study runs from the shipped
profiles.

Statistics of the three runs (from the `_stats.csv` files):

| Site | Records used | RMS delay spread, 15 dB window, after the outlier test of the NIST code (ns) | Reported by NIST for the run (ns) | RMS delay spread, all kept samples (ns) | RMS delay spread of the averaged profile (ns) | Taps |
|---|---|---|---|---|---|---|
| Steam plant | 12,815 | 32.6 | 35.3 | 44.8 | 54.8 | 76 |
| Machine shop | 11,099 | 65.3 | 64.9 | 82.4 | 93.4 | 53 |
| Automotive plant | 34,881 | 116.7 | 119.6 | 184.3 | 150.0 | 73 |

## Result file columns

`results/regime.csv`: `grid` and `map` (pilot map), `n_tones`, `n_pilots`, `profile_kind`
(`sweep` for the exponential delay-spread sweep, `site` for the factory profiles), `profile`,
`rms_delay_spread_ns`, `snr_db`, `estimator`, `error` (normalized mean squared error over the
active subcarriers) and `error_db`, `bias` (part of the error the estimator cannot follow) and
`noise` (part let through from the pilot noise), `edge_error` (mean over the two band-edge
subcarriers), `interior_error` (mean over the central half of the band), `real_multiplications`
per OFDM symbol.

`results/span.csv`: one row per grid, factory profile and SNR. `measured` (profile from the
NIST measurements), `rms_delay_spread_ns`, `pilot_spacing_khz` (mean pilot spacing),
`band_times_spread` (band width times RMS delay spread), `sample_period_ns`, `development`
(case inspected while the band term of the rule was set), `matched_db` (error of the matched
design), `best_taps`, `best_width_ns` and `best_loss_db` (uniform width with the smallest
exact error among `searched_taps` widths, and its loss relative to the matched design). For
each way of choosing the uniform width (`rule`: the span rule; `unbounded`: the rule without
the band term; `capped`: the rule truncated at the largest delay of the profile; `eight`:
eight times the RMS delay spread) the columns `<name>_span_ns`, `<name>_taps` and
`<name>_loss_db`. `prefix_loss_db` (prefix-wide design),
`exponential_loss_db` and `exponential_capped_loss_db` (exponential design with the same
delay spread, without and with truncation at the largest delay of the profile),
`model_matched_db` and `model_rule_db` (closed-form errors on an unbounded comb for the
matched design and for the rule width increased by one resolution cell), `rule_error_db`.

`results/span_curves.csv`: `grid`, `profile`, `rms_delay_spread_ns`, `snr_db`, `taps` and
`width_ns` of the uniform design, `error_db` (exact), `matched_db`, `channel_part` and
`noise_part` (the two terms of the exact error, linear), `model_noise_unbounded` and
`model_noise_band` (noise term `W F / g` at the width and at the width plus one resolution
cell), `model_channel_unbounded` and `model_channel_band` (channel term `exp(-W / d)` at the
same two widths), `rule_width_ns` (width set by the span rule), `wstar_ns` (unbounded-comb
optimum), `model_unbounded_db` and `model_band_db` (closed-form total error at the width and
at the width plus one resolution cell).

`results/spread_choice.csv`: designs on the measured profiles with two delay-spread
figures. `grid`, `profile`, `snr_db`, `statistic` (`averaged profile`: RMS delay spread of
the averaged profile; `reported for the site`: mean RMS delay spread that NIST reports),
`delay_spread_ns`, `largest_delay_ns`, for the span rule (`rule`) and the span rule truncated
at the largest delay (`capped`) the columns `rule_span_ns`, `rule_loss_db`, `capped_span_ns`
and `capped_loss_db`, and `exponential_loss_db` and `exponential_capped_loss_db` for the
exponential design without and with the truncation.

`results/bundles.csv`: NR type 1 map restricted to precoding bundles of `resource_blocks`
resource blocks, `band_mhz`, `profile`, `rms_delay_spread_ns`, `snr_db`, `matched_db` (matched
design within the bundle), `full_band_matched_db` (matched design over the whole 20 MHz
band), and the losses relative to the matched design within the bundle of the best uniform
width (`best_uniform_loss_db`), linear interpolation (`linear_loss_db`), the prefix-wide
design (`prefix_wide_loss_db`), the span rule (`span_rule_loss_db`) and the exponential
design (`exponential_loss_db`).

`results/truncation.csv`: NR type 1 and LTE maps, the seven exponential factory profiles, `grid`,
`profile`, `rms_delay_spread_ns`, `pilot_spacing_khz`, `snr_db`, `cut_db` (depth below the peak tap
at which the designs are truncated), `largest_delay_ns` (delay of that truncation), `profile_end_ns`
(largest delay of the channel), `matched_db` (error of the matched design), and the losses relative to
the matched design of the truncated exponential design (`exponential_truncated_loss_db`) and of the
truncated span rule (`rule_truncated_loss_db`).

`results/adaptive.csv`: one row per trial of a design configured from earlier pilots.
`grid`, `profile`, `rms_delay_spread_ns`, `snr_db`, `n_symbols` (earlier symbols `M`),
`trial`, `estimated_spread_ns` and `estimated_snr_db` (from the pilot correlation),
`rule_taps` and `rule_design_snr_db` (span-rule design built from the estimates),
`selected_taps` (taps kept by the transform-domain estimator), and the exact errors
(linear) of the designs, `rule_estimated` (span rule), `exponential_estimated` (exponential
design), `profile_estimated` (Wiener filter on all estimated cell powers),
`profile_significant` (on the significant cells only) and `significant_taps`.
`results/adaptive_reference.csv`: the exact errors of the designs that need no estimate in
the same cases, `matched`, `rule_true_statistics`, `exponential_true_statistics`,
`prefix_wide`, `linear` and `dft_prefix_window`.

`results/timefreq.csv`: NR type 1 grid, slots with `dmrs_symbols` DM-RS symbols, `profile`,
`rms_delay_spread_ns`, `speed_kmh`, `doppler_hz`, `snr_db`, `design` (time step and
frequency design), `error` (exact mean error over the data resource elements),
`optimal_error` (best linear estimator from all pilots of the slot) and `combined_snr_db`
(SNR after the time step).

`results/coded.csv`: coded link, one row per grid, profile, modulation, SNR and estimator.
`n_codewords`, `block_errors`, `bler`, `ber` (information bits), `info_bits` per codeword,
`measure_snr_loss_db` (SNR loss of the link-level measure at the same SNR) and `seed`.
`results/coded_summary.csv`, written by `experiments/make_tables.py`: `grid`, `profile`,
`modulation`, `estimator`, the SNR at a block error rate of 10 percent (`snr10`), its
difference to the perfectly known channel (`coded_loss`), the measure at that SNR
(`measure_loss`) and their difference (`deviation`).

`results/rate.csv`: `grid`, `profile`, `rms_delay_spread_ns`, `snr_db`, `estimator`,
`error_db`, `rate_bits` (mean achievable rate per subcarrier use when the estimation error
is treated as noise, Rayleigh fading), `perfect_rate_bits` (the same with a perfectly known
channel), `snr_loss_db` (difference of the SNRs at which a perfectly known channel reaches
the two rates), `predicted_loss_db` (10 log10((1 + g e) / (1 - e)) from the SNR g and the
error e).

`results/mismatch.csv`: `grid`, `profile`, `rms_delay_spread_ns`, `snr_db`, `design`
(exponential design or span rule with the delay spread times a factor, or uniform design over
a multiple of the delay spread or over the cyclic prefix), `design_scale_ns` (delay spread or
width given to the design), `error_db`, `matched_db` (error of the matched design),
`loss_db` (difference), `bias`, `noise`.

`results/validation.csv`: `map`, `n_tones`, `n_pilots`, `rms_delay_spread_ns`, `snr_db`,
`estimator`, `exact_mse`, `mc_mse` (Monte Carlo mean over 10,000 symbols),
`mc_half_width_95`, `relative_error_percent`, `inside_95`, `mc_ber` (QPSK bit error rate).

`results/ber.csv` and `results/ber_16qam.csv`: `grid`, `profile`, `rms_delay_spread_ns`,
`snr_db`, `estimator`, `exact_error_db`, `mc_error_db`, `mc_half_width_db`, `modulation`,
`ber`, `bit_errors`, `bits`, `n_symbols`, `seed`.

`results/cost.csv`: `grid`, `n_tones`, `n_pilots`, `estimator`, `real_multiplications`,
`design_ms` (time to build the estimator matrix), `dense_apply_us_per_symbol`,
`structured_apply_us_per_symbol` (where a structured implementation exists), `machine`.

`results/per_tone.csv`: `estimator`, `subcarrier`, `error`, `bias`, `noise` for the LTE grid,
automotive-plant profile, 15 dB SNR.

`results/app_check.json`: outcome of the check of the browser application. `page_runtime`
(versions of Python, NumPy, SciPy, Pyodide, the package and the browser in the page),
`reference_runtime` (versions under CPython), `cases`, `numbers_compared`,
`largest_absolute_difference`, `tolerance` (relative, with a floor of one unit) and
`differences_beyond_tolerance`.

`results/gaps.csv` and `results/recommendations.csv`: summaries written by
`experiments/make_tables.py` from `regime.csv` (gaps to the matched design over the
delay-spread sweep; the estimator with the fewest multiplications within 1 dB of the matched
design in each factory case).

`results/pilot_maps_small.csv` and `results/pilot_maps.csv`: a demonstration of the pilot-map
search of the library on a 64-subcarrier link, not reported in the paper. `pilot_maps_small.csv`:
`n_tones`, `n_pilots`, `rms_delay_spread_samples`, `snr_db`, `map` (anchored or centred rule),
`indices`, `error_db`, `optimum_db` and `optimum_indices` (exhaustive optimum),
`maps_enumerated`. `pilot_maps.csv`: `rms_delay_spread_ns`, `scenario`, `map`, `indices`,
`objective_db` (mean exact error over 10 and 20 dB SNR), `ga_seconds`, `ga_maps_evaluated`.

## Authors and licence

Ali Al Bataineh (aalbataineh@hct.ac.ae) and Lakshmana Kumar Ramasamy (lramasamy@hct.ac.ae),
Higher Colleges of Technology, Abu Dhabi, United Arab Emirates. The code is released under
the MIT License. Please cite the accompanying paper and the archived release,
https://doi.org/10.5281/zenodo.24630875, when you use the code.