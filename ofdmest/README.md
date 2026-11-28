# ofdmest

Exact error analysis and design of linear pilot-aided OFDM channel estimators.

A pilot-aided OFDM receiver turns a few pilot measurements into a channel estimate for
every subcarrier. The estimator is the receiver designer's choice: nearest pilot, linear or
cubic spline interpolation, a transform-domain (DFT) estimator, or a Wiener filter built on
an assumed delay profile. Every one of these is a linear map from the pilot observations to
the estimate, so its expected error follows exactly from the pilot map, the second-order
channel statistics (the power-delay profile) and the per-tone noise level. This package

- computes that error per subcarrier, in milliseconds, for standard pilot maps (5G NR
  DM-RS, LTE CRS, DVB-T2 scattered pilots) and custom maps;
- computes what the error costs a link: the effective SNR of detection with the estimate,
  the achievable rate that follows from it and the SNR loss relative to a perfectly known
  channel;
- designs the Wiener filter from the RMS delay spread alone, on an exponential profile
  (`exponential_design`) or on a uniform profile whose width follows a closed-form span rule
  (`rule_wiener`), either one optionally truncated at the largest delay of the channel, and
  finds the best uniform width by exact search;
- estimates the RMS delay spread, the SNR and the delay profile from the pilot observations
  of earlier symbols, so that these designs configure themselves (`ofdmest.adaptive`);
- computes the exact error of two-step time-frequency estimators over a slot with several
  pilot symbols and a moving terminal, and of the best linear estimator from all pilots of
  the slot (`ofdmest.timefreq`);
- checks the exact values against Monte Carlo simulation, simulates a convolutionally coded
  link with the channel estimate (`ofdmest.coded`), compares the computational cost of the
  estimators, and optimises free pilot maps for proprietary links, including maps that
  avoid tones hit by narrowband interference.

The single-symbol analysis assumes block fading within the symbol, a cyclic prefix longer
than the delay span and one antenna, and uses second-order statistics only. Bit and block
error rates are measured by simulation, not computed in closed form.

## Installation

```
pip install -e .
```

Requirements: Python 3.12, NumPy, SciPy, pandas and Matplotlib at the versions pinned in
`pyproject.toml`. Tested on Windows 11 with Python 3.12.10.

## First result in one minute

Exact error, rate and SNR loss of six estimators on a 20 MHz LTE grid with a 200 ns
exponential delay profile:

```
ofdmest error --grid lte:100 --profile exp:200ns --snr 0,15,30
```

Width of the uniform design profile of a Wiener filter for a hall with a 132 ns delay
spread, with the exact error of that design, of the exponential design with the same delay
spread, of the matched filter, of the prefix-wide design and of the best width found by
search:

```
ofdmest span --grid lte:100 --profile exp:132ns --snr 5,15,25 --search
```

Cheapest estimator within 1 dB of the matched Wiener filter in a factory hall (3GPP indoor
factory model, line of sight, 48,000 m3 hall with 14,560 m2 of surface):

```
ofdmest recommend --grid nr:51:30 --profile inf:48000:14560:los --snr 5,20
```

Error over a delay-spread and SNR grid, written to a CSV file:

```
ofdmest sweep --grid lte:100 --ds 20ns:2us:12 --snr 0:30:7 --out sweep.csv
```

Check the exact values against Monte Carlo simulation and report the QPSK bit error rate:

```
ofdmest validate --grid custom:64:312500:64:0.8us --map centred:8 --profile exp:100ns --snr 15
```

Optimise an 8-pilot map on a 64-tone proprietary link with an interferer on tones 20 to 27:

```
ofdmest search --grid custom:64:312500:64:0.8us --pilots 8 --profile exp:200ns --snr 10,20 --interference 20:28:20
```

## Using the library

```python
from ofdmest import (OfdmGrid, DelayProfile, lte_crs, LinearInterpolation, WienerFilter,
                     exact_error, exponential_design, link_quality, rule_wiener)

grid = OfdmGrid(1200, 15e3, fft_size=2048, cp_duration_s=4.69e-6)
pilots = lte_crs(100)
profile = DelayProfile.exponential(132e-9, grid.sample_period_s)
designs = (LinearInterpolation(), rule_wiener(grid, pilots, 132e-9, snr_db=15.0),
           exponential_design(grid, 132e-9), WienerFilter())
for est in designs:
    res = exact_error(est, grid, pilots, profile, snr_db=15.0)
    link = link_quality(est, grid, pilots, profile, snr_db=15.0)
    print(est.name, round(res.total_db, 2), "dB error,", round(link.snr_loss_db, 2), "dB SNR loss")
```

`exact_error` returns the per-tone error as well, split into the channel-mismatch part
(what the estimator cannot follow) and the noise part (what it lets through). A measured
delay profile is given as `DelayProfile(delays_s, powers)`; tones hit by interference are
given as an array of extra noise levels in dB.

`compare` evaluates the interpolators, the transform-domain estimator and the prefix-wide,
span-rule, exponential and matched Wiener designs at one operating point and returns the widths, errors,
SNR losses, rates and operation counts as a dictionary of plain numbers.
`compare_from_specs` does the same from the text notation of the command line, for example
`compare_from_specs("lte:100", "exp:132ns", 15.0)`. The browser application of the
repository, <https://aalbata.github.io/ofdmest/>, shows this comparison without any
installation.

## Designs from the delay spread

`exponential_design(grid, s)` builds the Wiener filter on an exponential profile with RMS
delay spread `s`, sampled on the sample grid and truncated at fifteen delay spreads or at
the cyclic prefix; `max_delay_s` truncates it at the largest delay of the channel, which helps
only when that delay is known down to the noise level of the design, and `snr_db` sets the design noise level (default: the actual one). It needs no
width. In the study it is the design to recommend: it is the matched filter whenever the
channel is exponential, and on measured factory profiles and with estimated statistics it
loses less than the uniform design of the span-rule width in most cases.

A Wiener filter designed on a uniform profile needs only the width of that profile. For a
channel with RMS delay spread `s`, pilots `F` hertz apart, a band of `B` hertz and a
signal-to-noise ratio `g`, `uniform_span_rule` returns

```
W = s ln(g / (F s)) - 1/B
```

capped by the cyclic prefix and by the alias-free range `1/F` of the comb. The subtraction
of `1/B` is limited to half of the first term, a safeguard for bands too narrow to resolve
the profile; in that case `best_uniform_span` finds the width by exact search.
`rule_wiener` builds the filter, and `comb_error_uniform_design` and `comb_error_matched`
give the closed-form errors on an unbounded comb from which the rule follows. On an
unbounded comb, `s ln(g / (F s))` is also the delay at which the gain of the exponential design
falls to one half.

## Configuring the design from received pilots

A receiver without a site survey can estimate what the designs need from the least-squares
pilot observations of earlier OFDM symbols with independent fading (one row per symbol):

```python
import numpy as np
from ofdmest import (OfdmGrid, DelayProfile, lte_crs, pilot_observations, estimate_spread_and_snr,
                     self_configured_exponential_wiener, exact_error)

grid = OfdmGrid(1200, 15e3, fft_size=2048, cp_duration_s=4.69e-6)
pilots = lte_crs(100)
channel = DelayProfile.exponential(132e-9, grid.sample_period_s, max_delay_s=4.69e-6)
Y = pilot_observations(grid, pilots, channel, 15.0, 16, np.random.default_rng(1))  # or measured pilots
stats = estimate_spread_and_snr(Y, grid, pilots)
design = self_configured_exponential_wiener(grid, pilots, stats)
print(stats.rms_delay_spread_s, stats.snr_db, exact_error(design, grid, pilots, channel, 15.0).total_db)
```

`estimate_spread_and_snr` takes the delay spread from the magnitudes of the pilot
correlation at two tone separations (about 1 MHz and twice that) and the SNR from the
correlation at the smallest separation; `self_configured_rule_wiener` builds the span-rule
design from the same estimate. `estimate_delay_profile`, `estimated_profile_wiener`
and `significant_tap_estimator` build the comparison designs from the delay-domain powers
of a pilot comb.

## Several pilot symbols and the coded link

`ofdmest.timefreq` gives the exact error of two-step estimators that combine the pilot
symbols of a slot in time (`time_averaging`, `time_wiener`) and then interpolate in
frequency, for the Clarke-Jakes time correlation of a terminal moving at a given Doppler
frequency, and the error of the best linear estimator from all pilots of the slot
(`optimal_error`). `nr_slot` places the DM-RS symbols of an NR slot as in 3GPP TS 38.211.
`simulate_coded` measures the block error rate of a link with the rate-1/2 convolutional
code of constraint length 7 (generators 133 and 171 octal), soft demapping with the channel
estimate and Viterbi decoding.

## Grid presets of the command line

| Preset | Meaning |
|---|---|
| `nr:<prb>[:<scs_khz>[:<type>]]` | 5G NR with the given resource blocks, subcarrier spacing (default 30 kHz) and DM-RS type 1 or 2 (3GPP TS 38.211) |
| `lte:<prb>` | LTE with cell-specific reference signals of port 0 (3GPP TS 36.211) |
| `dvbt2:<fft_k>:<pattern>[:<gi>]` | DVB-T2 scattered pilots PP1 to PP8 of one symbol (ETSI EN 302 755); large symbols are analysed over a window set with `--window` |
| `custom:<n>:<spacing_hz>:<fft>[:<cp>]` | any grid; give the map with `--map` |

Estimator names: `nearest`, `linear` (constant edges) or `linear:linear`, `spline`,
`dft[:window]`, `ridge[:lambda]`, `robust[:span]` (Wiener with a uniform profile), `wiener`
(matched) or `wiener:<delay spread>[:<design SNR>]` (exponential design with that delay
spread).

## Reproducing the study

The `experiments` folder holds the scripts that produced every table and figure of the
accompanying paper; `reproduce.py` regenerates them from the shipped result files (fast
path) or from scratch (`--full`).

## Authors and licence

Ali Al Bataineh and Lakshmana Kumar Ramasamy, Higher Colleges of Technology, Abu Dhabi,
United Arab Emirates. MIT License. Please cite the accompanying paper and the archived
release, https://doi.org/10.5281/zenodo.24630875, when you use the package.