"""Tests of the self-configuration, coded-link and time-frequency modules."""
import numpy as np
import pytest

from ofdmest import DelayProfile, OfdmGrid, OperatingPoint, WienerFilter, comb, lte_crs
from ofdmest.adaptive import (
    correlation_lags,
    estimate_delay_profile,
    estimate_spread_and_snr,
    estimated_profile,
    pilot_correlation,
    self_configured_rule_wiener,
    significant_tap_estimator,
)
from ofdmest.coded import conv_encode, simulate_coded, viterbi_decode
from ofdmest.simulate import pilot_observations
from ofdmest.timefreq import (
    Slot,
    frequency_terms,
    jakes_correlation,
    nr_slot,
    optimal_error,
    time_averaging,
    time_terms,
    time_wiener,
    two_step_error,
)

LTE = OfdmGrid(1200, 15e3, fft_size=2048, cp_duration_s=144.0 / (15000.0 * 2048.0))


def small_grid():
    return OfdmGrid(48, 312.5e3, fft_size=64, cp_duration_s=0.8e-6), comb(48, 4, 1)


def test_correlation_lags_on_lte_comb():
    smallest, lag = correlation_lags(lte_crs(100), LTE.spacing_hz, 1e6)
    assert smallest == 6
    assert lag == 66


def test_pilot_correlation_lag_zero_is_mean_power():
    pilots = lte_crs(100)
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((3, pilots.count)) + 1j * rng.standard_normal((3, pilots.count))
    assert pilot_correlation(Y, pilots, 0) == pytest.approx(np.mean(np.abs(Y) ** 2))


def test_spread_and_snr_recovered_for_exponential_profile():
    pilots = lte_crs(100)
    profile = DelayProfile.exponential(100e-9, LTE.sample_period_s, max_delay_s=LTE.cp_duration_s)
    Y = pilot_observations(LTE, pilots, profile, 15.0, 3000, np.random.default_rng(1))
    est = estimate_spread_and_snr(Y, LTE, pilots)
    assert est.rms_delay_spread_s == pytest.approx(profile.rms_delay_spread_s, rel=0.1)
    assert est.snr_db == pytest.approx(15.0, abs=0.5)
    assert est.n_symbols == 3000


def test_self_configured_rule_rounds_design_snr():
    pilots = lte_crs(100)
    profile = DelayProfile.exponential(60e-9, LTE.sample_period_s, max_delay_s=LTE.cp_duration_s)
    Y = pilot_observations(LTE, pilots, profile, 20.0, 64, np.random.default_rng(2))
    est = estimate_spread_and_snr(Y, LTE, pilots)
    design = self_configured_rule_wiener(LTE, pilots, est)
    snr = -10.0 * np.log10(design.design_noise_variance)
    assert snr == pytest.approx(round(est.snr_db), abs=1e-9)


def test_cell_profile_keeps_power_and_stays_inside_cells():
    pilots = lte_crs(100)
    profile = DelayProfile.exponential(132e-9, LTE.sample_period_s, max_delay_s=LTE.cp_duration_s)
    Y = pilot_observations(LTE, pilots, profile, 25.0, 128, np.random.default_rng(3))
    cells = estimate_delay_profile(Y, LTE, pilots, 10 ** -2.5)
    design = estimated_profile(cells, points_per_cell=4)
    assert design.n_taps == 4 * int(np.count_nonzero(cells.cell_powers > 0))
    assert design.max_delay_s <= (cells.n_cells - 0.5) * cells.cell_width_s
    taps = significant_tap_estimator(cells)
    assert np.all(cells.cell_powers[taps.taps] > cells.noise_variance / pilots.count)


def test_viterbi_round_trip_and_error_correction():
    rng = np.random.default_rng(4)
    info = rng.integers(0, 2, size=(20, 200), dtype=np.int8)
    coded = conv_encode(info)
    assert coded.shape == (20, 2 * 206)
    llr = (1.0 - 2.0 * coded) * 2.0
    llr[:, ::37] *= -1.0
    assert np.array_equal(viterbi_decode(llr), info)


def test_coded_link_without_noise_has_no_block_errors():
    grid, pilots = small_grid()
    profile = DelayProfile.exponential(60e-9, grid.sample_period_s, max_delay_s=0.8e-6)
    results = simulate_coded([WienerFilter()], grid, pilots, profile, 40.0, n_codewords=50, modulation="16qam", seed=5)
    assert [r.block_errors for r in results] == [0, 0]


def test_nr_slot_dmrs_positions():
    assert nr_slot(30e3, 0).pilot_symbols == (2,)
    assert nr_slot(30e3, 3).pilot_symbols == (2, 5, 8, 11)
    assert nr_slot(30e3, 1).symbol_duration_s == pytest.approx(0.5e-3 / 14)


def test_time_weights():
    slot = nr_slot(30e3, 2)
    assert np.allclose(time_averaging(slot).sum(axis=1), 1.0)
    W = time_wiener(slot, 100.0, 0.1)
    Rtp = jakes_correlation(slot.times_s[:, None] - slot.pilot_times_s[None, :], 100.0)
    assert np.allclose(np.sum(W * Rtp, axis=1), 1.0)


def _brute_force(grid, pilots, profile, slot, nu, var):
    tones = pilots.indices
    S = slot.n_symbols
    Rf = profile.covariance_block(np.arange(grid.n_subcarriers), np.arange(grid.n_subcarriers), grid.spacing_hz)
    Rt = jakes_correlation(slot.times_s[:, None] - slot.times_s[None, :], nu)
    R = np.kron(Rf, Rt)
    pidx = np.array([m * S + t for m in tones for t in slot.pilot_symbols])
    Rpp = R[np.ix_(pidx, pidx)] + var * np.eye(pidx.size)
    return R, pidx, Rpp


def test_optimal_and_two_step_errors_match_brute_force():
    grid, pilots = small_grid()
    profile = DelayProfile.exponential(60e-9, grid.sample_period_s, max_delay_s=0.8e-6)
    slot = Slot(71.4e-6, 14, (2, 7, 11))
    nu, var = 400.0, 0.05
    R, pidx, Rpp = _brute_force(grid, pilots, profile, slot, nu, var)
    A = np.linalg.solve(Rpp.T, R[:, pidx].T).T
    best = np.real(np.diag(R - A @ R[pidx, :])).reshape(grid.n_subcarriers, slot.n_symbols)
    assert np.allclose(optimal_error(grid, pilots, profile, slot, nu, var), best, atol=1e-12)
    Af = WienerFilter(None, var / 3).matrix(grid, pilots, OperatingPoint(profile, np.full(grid.n_subcarriers, var)))
    At = time_wiener(slot, 1.5 * nu, var)
    Atot = np.kron(Af, At)
    brute = np.real(np.diag(Atot @ Rpp @ Atot.conj().T - 2 * np.real(Atot @ R[pidx, :]) + R)).reshape(grid.n_subcarriers, slot.n_symbols)
    formula = two_step_error(frequency_terms(Af, grid, pilots, profile), time_terms(At, slot, nu), var)
    assert np.allclose(formula, brute, atol=1e-12)


def test_exponential_design_is_matched_on_exponential_channel():
    from ofdmest import exact_error, exponential_design

    pilots = lte_crs(100)
    profile = DelayProfile.exponential(74e-9, LTE.sample_period_s, max_delay_s=min(15 * 74e-9, LTE.cp_duration_s))
    matched = exact_error(WienerFilter(), LTE, pilots, profile, 15.0).total
    design = exact_error(exponential_design(LTE, profile.rms_delay_spread_s), LTE, pilots, profile, 15.0).total
    assert design == pytest.approx(matched, rel=1e-9)


def test_exponential_design_handles_extreme_spreads():
    from ofdmest import exponential_design

    tiny = exponential_design(LTE, 1e-12, 20.0)
    assert tiny.design_profile.n_taps == 1
    huge = exponential_design(LTE, 1e-3, 20.0)
    assert huge.design_profile.max_delay_s <= LTE.cp_duration_s * (1 + 1e-12)
    capped = exponential_design(LTE, 100e-9, max_delay_s=600e-9)
    assert capped.design_profile.max_delay_s <= 600e-9 * (1 + 1e-12)


def test_self_configured_exponential_and_significant_cells():
    from ofdmest.adaptive import self_configured_exponential_wiener

    pilots = lte_crs(100)
    profile = DelayProfile.exponential(132e-9, LTE.sample_period_s, max_delay_s=LTE.cp_duration_s)
    Y = pilot_observations(LTE, pilots, profile, 20.0, 32, np.random.default_rng(6))
    est = estimate_spread_and_snr(Y, LTE, pilots)
    design = self_configured_exponential_wiener(LTE, pilots, est)
    assert -10.0 * np.log10(design.design_noise_variance) == pytest.approx(round(est.snr_db), abs=1e-9)
    cells = estimate_delay_profile(Y, LTE, pilots, est.noise_variance)
    kept = estimated_profile(cells, points_per_cell=1, significant_only=True)
    threshold = cells.noise_variance / pilots.count
    assert kept.n_taps == int(np.count_nonzero(cells.cell_powers > threshold)) or kept.n_taps == 1
