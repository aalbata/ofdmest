"""Tables and inline numbers of the paper, generated from the result files only.

Writes tables/numbers.tex (one macro per number quoted in the text) and the table files in
tables/. When the paper sources are present next to this folder, every macro they use must
be defined here; the script checks that and stops otherwise.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
TABLES.mkdir(exist_ok=True)
PAPER = ROOT / "paper"

NR1, NR2, LTE = "NR 20 MHz, DM-RS type 1", "NR 20 MHz, DM-RS type 2", "LTE 20 MHz, CRS"
WIDE = [NR1, NR2, LTE]
T2 = ["DVB-T2 8K, PP1 (spacing 3)", "DVB-T2 8K, PP3 (spacing 6)", "DVB-T2 8K, PP5 (spacing 12)", "DVB-T2 8K, PP7 (spacing 24)"]
LINK = "Proprietary link, 8 centred pilots"
GSHORT = {NR1: "NR type 1", NR2: "NR type 2", LTE: "LTE CRS"}
STEAM, SHOP, AUTO = "NIST steam plant (36 ns)", "NIST machine shop (74 ns)", "NIST automotive plant (132 ns)"
PSHORT = {STEAM: "Steam plant, 36 ns", SHOP: "Machine shop, 74 ns", AUTO: "Automotive plant, 132 ns"}
LINEAR, SPLINE, NEAREST, DFT = "linear (constant edges)", "cubic spline (constant edges)", "nearest pilot", "DFT interpolation"
MATCHED, RULE = "Wiener (matched)", "Wiener (uniform, span rule)"
SHORT = {NEAREST: "Nearest pilot", LINEAR: "Linear", SPLINE: "Spline", DFT: "Transform domain", "DFT least squares (ridge)": "Tap fit (ridge)", MATCHED: "Wiener, matched", RULE: "Wiener, span rule"}
VALIDATION_MAPS = {"proprietary anchored": "64-subcarrier, anchored", "proprietary centred": "64-subcarrier, centred"}


def short(name: str) -> str:
    if name.startswith("Wiener (uniform to"):
        return "Wiener, prefix-wide"
    return SHORT.get(name, name)


def is_prefix(names: pd.Series) -> pd.Series:
    return names.str.startswith("Wiener (uniform to")


class Shown(str):
    """A formatted number that keeps its value and the number of decimals it was formatted with."""

    raw = float("nan")
    digits = 1


def fmt(v: float, nd: int = 1) -> str:
    text = Shown(f"{v:.{nd}f}")
    text.raw, text.digits = float(v), nd
    return text


def up(v: float, nd: int = 1) -> str:
    """Smallest number with ``nd`` decimals that is not below ``v``."""
    q = 10**nd
    return f"{math.ceil(v * q - 1e-9) / q:.{nd}f}"


def down(v: float, nd: int = 1) -> str:
    """Largest number with ``nd`` decimals that is not above ``v``."""
    q = 10**nd
    return f"{math.floor(v * q + 1e-9) / q:.{nd}f}"


ROUNDED_UP = {"CurveBandDevAuto", "CurveBandDevSteam", "CurvePlainDevAuto", "CurvePlainDevSteam", "ChannelBandDevAuto", "ChannelBandDevSteam", "ChannelPlainDevAuto", "ChannelPlainDevSteam",
              "ChannelEitherDevSteam", "SpreadRatioHighOne", "SpreadRatioHighSixteen", "SnrErrHighOne", "SnrErrHighSixteen", "BerEitherMaxDevDb"}
ROUNDED_DOWN = {"SpreadRatioLowOne", "SpreadRatioLowSixteen", "SnrErrLowOne", "SnrErrLowSixteen"}
ROUNDED_TO_NEAREST: set[str] = set()


def directed(out: dict) -> None:
    """Round maxima upward and minima downward, so that every bound quoted in the text holds.

    A macro is a maximum when its name has the word Max or Worst or is listed in ROUNDED_UP, and
    a minimum when its name has the word Min or is listed in ROUNDED_DOWN; the lower and upper
    ends of the 80 percent intervals are treated as minima and maxima. All other numbers stay
    rounded to the nearest digit. The maximum columns of the tables are rounded upward in the
    same way.
    """
    for name, value in out.items():
        if not isinstance(value, Shown) or name in ROUNDED_TO_NEAREST:
            continue
        words = re.findall(r"[A-Z][a-z]*", name)
        if "Max" in words or "Worst" in words or name in ROUNDED_UP:
            out[name] = up(value.raw, value.digits)
        elif "Min" in words or name in ROUNDED_DOWN:
            out[name] = down(value.raw, value.digits)


def share(pct: float, cases: str = "cases") -> str:
    """A share of cases in words: "every case", "no case" or "N percent of the cases"."""
    value = round(pct)
    if value >= 100:
        return "every case"
    if value <= 0:
        return "no case"
    return f"{value} percent of the {cases}"


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def counted(k: int, n: int) -> str:
    """A count of n cases in words: "all nine", "none of the nine" or "five of the nine"."""
    word = WORDS.get(n, str(n))
    if k == n:
        return f"all {word}"
    if k == 0:
        return f"none of the {word}"
    return f"{WORDS.get(k, str(k))} of the {word}"


def minus(text: str) -> str:
    """Typeset the sign of negative numbers as a mathematical minus."""
    return re.sub(r"(?<![\w.$-])-(?=\d)", "$-$", text)


def grouped(n: float) -> str:
    """An integer without commas, with thin spaces between groups of three digits from five digits on."""
    digits = str(int(n))
    if len(digits) <= 4:
        return digits
    groups = []
    while digits:
        groups.insert(0, digits[-3:])
        digits = digits[:-3]
    return "\\,".join(groups)


def table(name: str, caption: str, label: str, spec: str, header: str, body: list[str], wide: bool = False, tabcolsep: float = 3.5, placement: str = "t") -> None:
    """Write a table float with the title of the caption above the table and its legend underneath."""
    env = "table*" if wide else "table"
    body = [minus(line) for line in body]
    title, _, legend = caption.partition(". ")
    if len(title.split()) > 15:
        raise ValueError(f"{name}: the table title has more than 15 words")
    notes = f"\\par\\smallskip\n{{\\leftskip=0pt\\raggedright {legend}\\par}}\n" if legend else ""
    text = (f"\\begin{{{env}}}[{placement}]\n\\caption{{{title}}}\n\\label{{{label}}}\n\\centering\n\\footnotesize\n\\setlength{{\\tabcolsep}}{{{tabcolsep}pt}}\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header}\n\\midrule\n" + "\n".join(body) + f"\n\\bottomrule\n\\end{{tabular}}\n{notes}\\end{{{env}}}\n")
    (TABLES / f"{name}.tex").write_text(text)


def macros_from_validation(v: pd.DataFrame, out: dict) -> None:
    out["ValCells"] = str(len(v))
    out["ValInsidePct"] = fmt(100 * v.inside_95.mean(), 1)
    out["ValMaxRelPct"] = fmt(v.relative_error_percent.abs().max(), 1)
    out["ValMedianRelPct"] = fmt(v.relative_error_percent.abs().median(), 2)
    out["ValMaps"] = str(v["map"].nunique())
    out["ValEstimators"] = str(int(v.groupby("map").estimator.nunique().max()))
    out["ValSymbols"] = grouped(10000)
    rows = []
    for m, g in v.groupby("map", sort=False):
        rows.append(f"{VALIDATION_MAPS.get(m, m)} & {g.n_pilots.iloc[0]}/{g.n_tones.iloc[0]} & {len(g)} & {100*g.inside_95.mean():.0f} & {up(g.relative_error_percent.abs().max(), 2)} \\\\")
    table("validation", "Check of the exact error against simulation. Monte Carlo simulation with " + grouped(10000) + " symbols per case; pilots per analysed subcarriers, number of cases, share of cases in percent whose exact value lies inside the 95 percent interval of the simulation, and largest relative deviation in percent",
          "tab:validation", "lcccc", "Map & Pilots & Cases & Inside & Dev. \\\\", rows, tabcolsep=1.8)


def macros_from_regime(r: pd.DataFrame, out: dict) -> None:
    sweep = r[r.profile_kind == "sweep"]
    sites = r[r.profile_kind == "site"]
    # Share of site cells in which the span-rule design is within 1 dB of the matched filter.
    rec_rows = []
    for (grid, prof, snr), h in sites.groupby(["grid", "profile", "snr_db"], sort=False):
        ref = h[h.estimator == MATCHED].error_db.iloc[0]
        ok = h[h.error_db <= ref + 1.0].sort_values(["real_multiplications", "error_db"])
        rec_rows.append({"grid": grid, "profile": prof, "snr_db": snr, "cheapest_within_1db": ok.iloc[0].estimator, "matched_db": ref,
                         "rule_db": h[h.estimator == RULE].error_db.iloc[0], "prefix_db": h[is_prefix(h.estimator)].error_db.iloc[0], "linear_db": h[h.estimator == LINEAR].error_db.iloc[0]})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(RESULTS / "recommendations.csv", index=False)
    out["SiteCells"] = str(len(rec))
    for name, word in (("small hall LOS", "InfSmallLos"), ("small hall NLOS", "InfSmallNlos"), ("large hall LOS", "InfLargeLos"), ("large hall NLOS", "InfLargeNlos")):
        label = next(p for p in sites.profile.unique() if p.startswith("3GPP InF " + name + " ("))
        out[f"{word}Ns"] = label.split("(")[1].split(" ")[0]
    out["RuleWithinOneDbPct"] = fmt(100 * (rec.rule_db <= rec.matched_db + 1.0).mean(), 0)
    out["PrefixWithinOneDbPct"] = fmt(100 * (rec.prefix_db <= rec.matched_db + 1.0).mean(), 0)
    out["PrefixWithinOneDbShare"] = share(100 * (rec.prefix_db <= rec.matched_db + 1.0).mean())
    # Site table: matched Wiener, span-rule design, prefix-wide design and linear interpolation.
    lines = []
    rule_losses, cp_losses, lin_gaps = [], [], []
    values = {}
    for prof in (STEAM, SHOP, AUTO):
        for snr in (5.0, 15.0, 25.0):
            for grid in WIDE:
                h = sites[(sites.grid == grid) & (sites.profile == prof) & (sites.snr_db == snr)]
                matched = float(h[h.estimator == MATCHED].error_db.iloc[0])
                rule = float(h[h.estimator == RULE].error_db.iloc[0])
                prefix = float(h[is_prefix(h.estimator)].error_db.iloc[0])
                linear = float(h[h.estimator == LINEAR].error_db.iloc[0])
                rule_losses.append(rule - matched)
                cp_losses.append(prefix - matched)
                lin_gaps.append(linear - matched)
                values[(grid, prof, snr)] = (matched, rule, prefix, linear)
    site_heads = {STEAM: "Steam, 36 ns", SHOP: "Shop, 74 ns", AUTO: "Automotive, 132 ns"}
    for grid in WIDE:
        for k, label in enumerate(("Wiener, exponential", "Wiener, span rule", "Wiener, prefix-wide", "Linear")):
            cells = [f"{values[(grid, prof, snr)][k]:.1f}" for prof in (STEAM, SHOP, AUTO) for snr in (5.0, 15.0, 25.0)]
            lines.append(f"{GSHORT[grid] if k == 0 else ''} & {label} & " + " & ".join(cells) + " \\\\")
        if grid != WIDE[-1]:
            lines.append("\\midrule")
    header = " & & " + " & ".join("\\multicolumn{3}{c}{" + site_heads[p] + "}" for p in (STEAM, SHOP, AUTO)) + " \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}\nMap & Design & 5 & 15 & 25 & 5 & 15 & 25 & 5 & 15 & 25 \\\\"
    table("sites", "Error at the NIST delay spreads on the NR and LTE maps. Error in dB at the exponential profiles with the NIST delay spreads, for SNRs of 5, 15 and 25~dB (column heads); on these profiles the exponential design is the matched design",
          "tab:sites", "ll rrr rrr rrr", header, lines, wide=True, tabcolsep=3.5)
    out["SiteRuleLossMin"] = fmt(min(rule_losses))
    out["SiteRuleLossMax"] = fmt(max(rule_losses))
    out["SiteCpLossMin"] = fmt(min(cp_losses))
    out["SiteCpLossMax"] = fmt(max(cp_losses))
    out["SiteLinearGapMin"] = fmt(min(lin_gaps))
    out["SiteLinearGapMax"] = fmt(max(lin_gaps))
    interp = sites[(sites.snr_db <= 25.0) & sites.estimator.isin([LINEAR, SPLINE]) & sites.grid.isin(WIDE)]
    out["InterpBiasShareMaxPct"] = fmt(100 * (interp.bias / (interp.bias + interp.noise)).max(), 1)

    def err(grid, prof, snr, est):
        h = r[(r.grid == grid) & (r.profile == prof) & (r.snr_db == snr) & (r.estimator == est)]
        return float(h.error_db.iloc[0])

    out["LteAutoLinearFifteen"] = fmt(err(LTE, AUTO, 15, LINEAR))
    out["LteAutoMatchedFifteen"] = fmt(err(LTE, AUTO, 15, MATCHED))
    out["LteAutoGapFifteen"] = fmt(err(LTE, AUTO, 15, LINEAR) - err(LTE, AUTO, 15, MATCHED))
    out["LteSteamMatchedFifteen"] = fmt(err(LTE, STEAM, 15, MATCHED))
    out["NrOneShopLinearFifteen"] = fmt(err(NR1, SHOP, 15, LINEAR))
    out["NrOneShopMatchedFifteen"] = fmt(err(NR1, SHOP, 15, MATCHED))
    out["LteAutoNoiseGainLinear"] = fmt(10 ** (1.5 + err(LTE, AUTO, 15, LINEAR) / 10), 2)
    out["LteAutoNoiseGainMatched"] = fmt(10 ** (1.5 + err(LTE, AUTO, 15, MATCHED) / 10), 2)
    # Gaps to the matched filter over the delay-spread sweep (kept as a result file).
    lines = []
    for grid in WIDE + T2:
        g = sweep[sweep.grid == grid]
        for snr in (5.0, 15.0, 25.0):
            h = g[g.snr_db == snr]
            ref = h[h.estimator == MATCHED].set_index("rms_delay_spread_ns").error_db
            lin = h[h.estimator == LINEAR].set_index("rms_delay_spread_ns").error_db
            uni = h[is_prefix(h.estimator)].set_index("rms_delay_spread_ns").error_db
            rule = h[h.estimator == RULE].set_index("rms_delay_spread_ns").error_db
            dft = h[h.estimator == DFT].set_index("rms_delay_spread_ns").error_db if (h.estimator == DFT).any() else None
            lines.append((grid, snr, float((lin - ref).min()), float((lin - ref).max()), float((uni - ref).min()), float((uni - ref).max()), float((rule - ref).min()), float((rule - ref).max()), float((dft - ref).max()) if dft is not None else np.nan))
    gap = pd.DataFrame(lines, columns=["grid", "snr_db", "linear_gap_min_db", "linear_gap_max_db", "prefix_gap_min_db", "prefix_gap_max_db", "rule_gap_min_db", "rule_gap_max_db", "dft_gap_max_db"])
    gap.to_csv(RESULTS / "gaps.csv", index=False)
    wide = gap[gap.grid.isin(WIDE)]
    out["SweepPoints"] = str(sweep.groupby("grid").rms_delay_spread_ns.nunique().iloc[0])
    three = sweep
    keys = ["grid", "snr_db", "rms_delay_spread_ns"]
    rule_gap = (three[three.estimator == RULE].set_index(keys).error_db - three[three.estimator == MATCHED].set_index(keys).error_db).reset_index()
    out["SweepRuleGapMaxLong"] = fmt(rule_gap[rule_gap.rms_delay_spread_ns >= 19.0].error_db.max())
    out["SweepRuleGapMaxShort"] = fmt(rule_gap[rule_gap.rms_delay_spread_ns < 19.0].error_db.max())
    out["SweepShortMaxNs"] = fmt(float(rule_gap[rule_gap.rms_delay_spread_ns < 19.0].rms_delay_spread_ns.max()), 0)
    out["SweepPrefixGapMaxWide"] = fmt(wide.prefix_gap_max_db.max(), 0)
    out["SweepPrefixGapMinWide"] = fmt(wide.prefix_gap_min_db.min())
    out["SweepLinearGapMaxWide"] = fmt(wide.linear_gap_max_db.max(), 0)
    high = sweep[(sweep.snr_db >= 15.0) & sweep.grid.isin([NR1, LTE])]
    dft_gap = (high[high.estimator == DFT].set_index(keys).error_db - high[high.estimator == MATCHED].set_index(keys).error_db).groupby(level=[0, 1]).max()
    out["SweepDftGapMinHighSnr"] = fmt(dft_gap.min(), 0)
    out["SweepDftGapMaxHighSnr"] = fmt(dft_gap.max(), 0)
    fifteen = sites[sites.grid.isin(WIDE) & (sites.snr_db == 15.0)]
    cell = ["grid", "profile"]
    near_lin = fifteen[fifteen.estimator == NEAREST].set_index(cell).error_db - fifteen[fifteen.estimator == LINEAR].set_index(cell).error_db
    out["NearestMinusLinearMin"] = fmt(near_lin.min())
    out["NearestMinusLinearMax"] = fmt(near_lin.max())


def macros_from_curves(cv: pd.DataFrame, sp: pd.DataFrame, out: dict) -> None:
    """Agreement of the closed forms with the exact error on the falling side of the curves."""
    wide_for_low, narrow_for_high = [], []
    for (grid, profile), g in cv.groupby(["grid", "profile"]):
        cells = sp[(sp.grid == grid) & (sp.profile == profile)].set_index("snr_db")
        low, high = g[g.snr_db == 5.0].set_index("taps"), g[g.snr_db == 25.0].set_index("taps")
        taps_low, taps_high = int(cells.loc[5.0].rule_taps), int(cells.loc[25.0].rule_taps)
        wide_for_low.append(low.loc[taps_high].error_db - low.loc[taps_high].matched_db)
        narrow_for_high.append(high.loc[taps_low].error_db - high.loc[taps_low].matched_db)
    out["HighSnrWidthAtLowSnrMin"] = fmt(min(wide_for_low))
    out["HighSnrWidthAtLowSnrMax"] = fmt(max(wide_for_low))
    out["LowSnrWidthAtHighSnrMin"] = fmt(min(narrow_for_high))
    out["LowSnrWidthAtHighSnrMax"] = fmt(max(narrow_for_high))
    for tag, profile in (("Auto", AUTO), ("Steam", STEAM)):
        band, plain = [], []
        for _, h in cv[cv.profile == profile].groupby(["grid", "snr_db"]):
            best = h.loc[h.error_db.idxmin(), "width_ns"]
            fall = h[(h.width_ns < best) & (h.width_ns >= 2 * h.rms_delay_spread_ns)]
            band.append((fall.error_db - fall.model_band_db).abs().max())
            plain.append((fall.error_db - fall.model_unbounded_db).abs().max())
        out[f"CurveBandDev{tag}"] = fmt(max(band))
        out[f"CurvePlainDev{tag}"] = fmt(max(plain))
    if "noise_part" in cv.columns:
        noise_band, noise_plain = [], []
        channel = {AUTO: ([], []), STEAM: ([], [])}
        for (_, profile, _), h in cv.groupby(["grid", "profile", "snr_db"]):
            best = h.loc[h.error_db.idxmin(), "width_ns"]
            fall = h[(h.width_ns < best) & (h.width_ns >= 2 * h.rms_delay_spread_ns)]
            noise_band += list(fall.noise_part / fall.model_noise_band)
            noise_plain += list(fall.noise_part / fall.model_noise_unbounded)
            if profile in channel:
                channel[profile][0].append(float((10 * np.log10(fall.channel_part / fall.model_channel_band)).abs().max()))
                channel[profile][1].append(float((10 * np.log10(fall.channel_part / fall.model_channel_unbounded)).abs().max()))
        for tag, profile in (("Auto", AUTO), ("Steam", STEAM)):
            out[f"ChannelBandDev{tag}"] = fmt(max(channel[profile][0]))
            out[f"ChannelPlainDev{tag}"] = fmt(max(channel[profile][1]))
        out["ChannelEitherDevSteam"] = fmt(max(max(channel[STEAM][0]), max(channel[STEAM][1])))
        out["NoiseBandRatioMin"] = fmt(min(noise_band), 2)
        out["NoiseBandRatioMax"] = fmt(max(noise_band), 2)
        out["NoisePlainRatioMin"] = fmt(min(noise_plain), 2)
        out["NoisePlainRatioMax"] = fmt(max(noise_plain), 2)


def macros_from_choice(ch: pd.DataFrame, out: dict) -> None:
    """Span rule on the measured profiles with the delay spread reported for the site."""
    site = ch[ch.statistic == "reported for the site"]
    out["SurveyLossMaxWideMeas"] = fmt(site.rule_loss_db.max())
    out["SurveyLossMedianWideMeas"] = fmt(site.rule_loss_db.median())
    for tag, name in (("Steam", "steam plant"), ("Shop", "machine shop"), ("Auto", "automotive plant")):
        g = ch[ch.profile.str.contains(name)]
        out[f"SurveyLossMax{tag}"] = fmt(g[g.statistic == "reported for the site"].rule_loss_db.max())
        out[f"ProfileLossMax{tag}"] = fmt(g[g.statistic == "averaged profile"].rule_loss_db.max())
        if "exponential_loss_db" in g.columns:
            out[f"SurveyExpLossMax{tag}"] = fmt(g[g.statistic == "reported for the site"].exponential_loss_db.max())
            out[f"ProfileExpLossMax{tag}"] = fmt(g[g.statistic == "averaged profile"].exponential_loss_db.max())
    if "exponential_loss_db" in ch.columns:
        out["SurveyExpLossMaxWideMeas"] = fmt(site.exponential_loss_db.max())
        out["SurveyExpCappedLossMaxWideMeas"] = fmt(site.exponential_capped_loss_db.max())
        out["SurveyCappedLossMaxWideMeas"] = fmt(site.capped_loss_db.max())
    rule_width = ch[(ch.statistic == "averaged profile")]
    beyond = rule_width[rule_width.rule_span_ns > rule_width.largest_delay_ns].groupby("profile").snr_db.min()
    out["RuleBeyondEndFromMin"] = fmt(beyond.min(), 0)
    out["RuleBeyondEndFromMax"] = fmt(beyond.max(), 0)


def macros_from_span(sp: pd.DataFrame, out: dict) -> None:
    sp = sp.copy()
    sp["rule_vs_best"] = sp.rule_loss_db - sp.best_loss_db
    wide = sp[sp.grid.isin(WIDE)]
    narrow = sp[sp.grid.isin(T2)]
    link = sp[sp.grid == LINK]
    expo = wide[~wide.measured]
    meas = wide[wide.measured]
    out["SpanCells"] = str(len(sp))
    out["SpanCellsDev"] = str(int(sp.development.sum()))
    out["SpanCellsEval"] = str(int((~sp.development).sum()))
    out["SpanCellsWideExp"] = str(len(expo))
    out["SpanCellsWideExpEval"] = str(int((~expo.development).sum()))
    out["SpanCellsWideMeas"] = str(len(meas))
    out["SpanCellsNarrow"] = str(len(narrow))
    out["SpanCellsLink"] = str(len(link))
    for tag, g in (("WideExp", expo), ("WideMeas", meas), ("Wide", wide), ("Narrow", narrow), ("NarrowExp", narrow[~narrow.measured]), ("NarrowMeas", narrow[narrow.measured]), ("Link", link)):
        for col, name in (("rule_loss_db", "Rule"), ("best_loss_db", "Best"), ("eight_loss_db", "Eight"), ("prefix_loss_db", "Prefix"), ("unbounded_loss_db", "Unbounded"), ("capped_loss_db", "Capped"), ("exponential_loss_db", "Exp"), ("exponential_capped_loss_db", "ExpCapped")):
            digits = 2 if tag == "WideExp" and name in ("Rule", "Best") else 1
            out[f"{name}LossMax{tag}"] = fmt(g[col].max(), digits)
            out[f"{name}LossMin{tag}"] = fmt(g[col].min(), digits)
            out[f"{name}LossMedian{tag}"] = fmt(g[col].median())
        out[f"RuleVsBestMax{tag}"] = fmt(g.rule_vs_best.max(), 2)
    out["RuleVsBestMaxWideExpEval"] = fmt(expo[~expo.development].rule_vs_best.max(), 2)
    out["RuleVsBestMaxWideExpDev"] = fmt(expo[expo.development].rule_vs_best.max(), 2)
    out["RuleLossMaxWideMeasLowSnr"] = fmt(meas[meas.snr_db <= 15.0].rule_loss_db.max())
    out["RuleLossMaxWideMeasHighSnr"] = fmt(meas[meas.snr_db > 15.0].rule_loss_db.max())
    bands = (("Low", meas.snr_db <= 10.0), ("Mid", meas.snr_db == 15.0), ("High", meas.snr_db >= 20.0), ("ToFifteen", meas.snr_db <= 15.0), ("AboveFifteen", meas.snr_db > 15.0), ("Twenty", meas.snr_db == 20.0), ("FromTwentyFive", meas.snr_db >= 25.0))
    for band, mask in bands:
        g = meas[mask]
        for col, name in (("rule_loss_db", "Rule"), ("capped_loss_db", "Capped"), ("exponential_loss_db", "Exp"), ("exponential_capped_loss_db", "ExpCapped")):
            out[f"{name}MeasMedian{band}"] = fmt(g[col].median())
            out[f"{name}MeasMax{band}"] = fmt(g[col].max())
    out["ExpBetterThanRuleMeas"] = str(int((meas.exponential_loss_db < meas.rule_loss_db).sum()))
    out["ExpCappedBetterThanCappedMeas"] = str(int((meas.exponential_capped_loss_db < meas.capped_loss_db).sum()))
    out["MeasCases"] = str(len(meas))
    to_fifteen, above_fifteen = meas[meas.snr_db <= 15.0], meas[meas.snr_db > 15.0]
    out["MeasCasesToFifteen"] = str(len(to_fifteen))
    out["MeasCasesAboveFifteen"] = str(len(above_fifteen))
    out["ExpCappedBetterToFifteen"] = str(int((to_fifteen.exponential_capped_loss_db < to_fifteen.capped_loss_db).sum()))
    out["ExpCappedBetterAboveFifteen"] = str(int((above_fifteen.exponential_capped_loss_db < above_fifteen.capped_loss_db).sum()))
    out["ExpCapHelpsMeas"] = str(int((meas.exponential_capped_loss_db < meas.exponential_loss_db).sum()))
    out["ExpCapHelpsMeasShare"] = share(100 * float((meas.exponential_capped_loss_db < meas.exponential_loss_db).mean()))
    out["ExpBetterThanRuleMeasShare"] = share(100 * float((meas.exponential_loss_db < meas.rule_loss_db).mean()))
    out["ExpCappedBetterToFifteenShare"] = share(100 * float((to_fifteen.exponential_capped_loss_db < to_fifteen.capped_loss_db).mean()))
    for band, mask in (("Twenty", meas.snr_db == 20.0), ("FromTwentyFive", meas.snr_db >= 25.0)):
        g = meas[mask]
        out[f"MeasCases{band}"] = str(len(g))
        out[f"ExpCappedBetter{band}"] = str(int((g.exponential_capped_loss_db < g.capped_loss_db).sum()))
    narrow_meas = narrow[narrow.measured]
    rule_better = narrow_meas.rule_loss_db < narrow_meas.exponential_loss_db
    out["NarrowMeasCases"] = str(len(narrow_meas))
    out["NarrowMeasRuleBetter"] = str(int(rule_better.sum()))
    out["NarrowMeasRuleBetterMaxDb"] = fmt(float((narrow_meas.exponential_loss_db - narrow_meas.rule_loss_db)[rule_better].max()), 2)
    out["ExpMatchedDevMaxWideExp"] = fmt(float(expo.exponential_loss_db.abs().max()), 2)
    seven = sp[sp.grid.isin(WIDE + T2)]
    out["ExpWithinOneDbPct"] = fmt(100 * (seven.exponential_loss_db <= 1.0).mean(), 0)
    out["SevenMapCases"] = str(len(seven))
    seven_meas = seven[seven.measured]
    out["SevenMapMeasCases"] = str(len(seven_meas))
    out["ExpWithinOneDbMeasPct"] = fmt(100 * (seven_meas.exponential_loss_db <= 1.0).mean(), 0)
    out["RuleWithinOneDbMeasPct"] = fmt(100 * (seven_meas.rule_loss_db <= 1.0).mean(), 0)
    out["BestBetterThanExpMeas"] = str(int((meas.best_loss_db < meas.exponential_loss_db).sum()))
    for tag, word in (("Steam", "steam plant"), ("Shop", "machine shop"), ("Auto", "automotive plant")):
        g = above_fifteen[above_fifteen.profile.str.contains(word)]
        out[f"ExpCappedBetterAboveFifteen{tag}"] = str(int((g.exponential_capped_loss_db < g.capped_loss_db).sum()))
        out[f"ExpCappedBetterAboveFifteen{tag}Text"] = counted(int((g.exponential_capped_loss_db < g.capped_loss_db).sum()), len(g))
        out[f"MeasCasesAboveFifteen{tag}"] = str(len(g))
    beta = seven.pilot_spacing_khz * 1e3 * seven.rms_delay_spread_ns * 1e-9 / 10 ** (seven.snr_db / 10)
    out["XWstarMax"] = fmt(float((beta * np.log(1 / beta)).max()), 2)
    out["ExpWithinOneDbLinkPct"] = fmt(100 * (link.exponential_loss_db <= 1.0).mean(), 0)
    link_meas = link[link.measured]
    out["ExpLossMaxLinkMeas"] = fmt(float(link_meas.exponential_loss_db.max()), 1)
    out["BestLossMaxLinkMeas"] = fmt(float(link_meas.best_loss_db.max()), 1)
    out["RuleLossMaxLinkExp"] = fmt(float(link[~link.measured].rule_loss_db.max()), 1)
    out["UniformGapMedianWideExp"] = fmt(expo.best_loss_db.median(), 2)

    def closed_gap(row: pd.Series) -> float:
        """Gap of the best uniform design to the matched design on an unbounded comb, Equations (7) and (8)."""
        spacing, decay, snr = row.pilot_spacing_khz * 1e3, row.rms_delay_spread_ns * 1e-9, 10 ** (row.snr_db / 10)
        beta = spacing * decay / snr
        width = np.linspace(0.01, 60.0, 60000) * decay
        x = width * spacing / snr
        uniform = x / (1 + x) + np.exp(-width / decay) * (1 + 2 * x) / (1 + x) ** 2
        return float(10 * np.log10(uniform.min() / (beta * np.log(1 + 1 / beta))))

    gaps = expo.apply(closed_gap, axis=1)
    out["ClosedGapMin"] = fmt(gaps.min(), 2)
    out["ClosedGapMax"] = fmt(gaps.max(), 2)
    out["ClosedGapDevMax"] = fmt((expo.best_loss_db - gaps).abs().max(), 2)
    out["CappedVsBestMaxWideMeas"] = fmt((meas.capped_loss_db - meas.best_loss_db).max(), 1)
    out["RuleTapsWithinOnePctWideExp"] = fmt(100 * ((expo.rule_taps - expo.best_taps).abs() <= 1).mean(), 0)
    below = pd.concat([expo.matched_db - expo.model_matched_db, expo.rule_error_db - expo.model_rule_db])
    out["ModelBelowMin"] = fmt(below.min())
    out["ModelBelowMax"] = fmt(below.max())
    loss_dev = ((expo.model_rule_db - expo.model_matched_db) - expo.rule_loss_db).abs()
    out["ModelLossDevMax"] = fmt(loss_dev.max(), 2)
    out["BandTimesSpreadMinWide"] = fmt(wide.band_times_spread.min(), 1)
    out["BandTimesSpreadMaxNarrow"] = fmt(narrow.band_times_spread.max(), 2)
    out["NarrowSafeguardPct"] = fmt(100 * ((narrow.unbounded_span_ns - narrow.rule_span_ns) < 1e9 / (narrow.band_times_spread / (narrow.rms_delay_spread_ns * 1e-9)) - 1e-6).mean(), 0)
    out["MeasuredEndMin"] = fmt((meas.capped_span_ns.where(meas.snr_db == 30.0) / meas.rms_delay_spread_ns).min(), 0)
    out["MeasuredEndMax"] = fmt((meas.capped_span_ns.where(meas.snr_db == 30.0) / meas.rms_delay_spread_ns).max(), 0)
    cells_per_ns = expo.band_times_spread / expo.rms_delay_spread_ns
    offset = (expo.unbounded_span_ns - expo.best_width_ns) * cells_per_ns
    out["BandOffsetMean"] = fmt(offset.mean(), 2)
    out["BandOffsetMin"] = fmt(offset.min())
    out["BandOffsetMax"] = fmt(offset.max())
    out["EightLossMaxWideMeasHighSnr"] = fmt(meas[meas.snr_db > 15.0].eight_loss_db.max())
    out["EightLossZeroDbMaxWideExp"] = fmt(expo[expo.snr_db == 0.0].eight_loss_db.max())
    out["LinkRuleWithinOneDbOfBestPct"] = fmt(100 * (link.rule_vs_best <= 1.0).mean(), 0)
    auto = sp[(sp.grid == LTE) & (sp.profile == AUTO)].set_index("snr_db")
    first = auto.iloc[0]
    out["LteAutoFd"] = fmt(first.pilot_spacing_khz * 1e3 * first.rms_delay_spread_ns * 1e-9, 3)
    for snr, word in ((5.0, "Five"), (15.0, "Fifteen"), (25.0, "TwentyFive")):
        row = auto.loc[snr]
        out[f"RuleFactor{word}"] = fmt(row.rule_taps * row.sample_period_ns / row.rms_delay_spread_ns)
        out[f"BestFactor{word}"] = fmt(row.best_width_ns / row.rms_delay_spread_ns)
        out[f"EightLossAuto{word}"] = fmt(row.eight_loss_db)
        out[f"RuleLossAuto{word}"] = fmt(row.rule_loss_db)
    body = []
    groups = [("NR type 1, exponential", expo[expo.grid == NR1]), ("NR type 2, exponential", expo[expo.grid == NR2]), ("LTE CRS, exponential", expo[expo.grid == LTE]),
              ("NR and LTE, measured", meas), ("DVB-T2, exponential", narrow[~narrow.measured]), ("DVB-T2, measured", narrow[narrow.measured]),
              ("64-subcarrier link, exponential", link[~link.measured]), ("64-subcarrier link, measured", link[link.measured])]
    for name, g in groups:
        cells = [f"{g[c].median():.1f} & {up(g[c].max())}" for c in ("best_loss_db", "rule_loss_db", "exponential_loss_db", "prefix_loss_db")]  # columns in caption order
        body.append(f"{name} & {len(g)} & " + " & ".join(cells) + " \\\\")
    header = " & & \\multicolumn{2}{c}{Best uniform} & \\multicolumn{2}{c}{Span rule} & \\multicolumn{2}{c}{Exponential} & \\multicolumn{2}{c}{Prefix-wide} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nMap and profiles & Cases & Med. & Max & Med. & Max & Med. & Max & Med. & Max \\\\"
    table("span", "Loss of the designs built from the delay spread. Loss relative to the matched design (dB), median and maximum over the factory profiles and seven SNRs, for the uniform design with the best width and with the span-rule width, the exponential design and the prefix-wide design",
          "tab:span", "lr rr rr rr rr", header, body, wide=True, tabcolsep=4.5)


def macros_from_rate(rt: pd.DataFrame, out: dict) -> None:
    rt = rt.copy()
    rt["simple_db"] = 10 * np.log10(1 + 10 ** (rt.snr_db / 10) * 10 ** (rt.error_db / 10))
    rt["dev"] = (rt.simple_db - rt.snr_loss_db).abs()
    wide = rt[rt.grid.isin(WIDE)]
    auto = rt[(rt.grid == LTE) & (rt.profile == AUTO) & (rt.snr_db == 15.0)].set_index("estimator")
    names = {"Linear": LINEAR, "Matched": MATCHED, "Rule": RULE, "Nearest": NEAREST, "Spline": SPLINE, "Dft": DFT}
    for key, est in names.items():
        out[f"RateLoss{key}"] = fmt(auto.loc[est].snr_loss_db, 2 if key in ("Matched", "Rule") else 1)
    out["RateLossPrefix"] = fmt(auto[is_prefix(pd.Series(auto.index, index=auto.index))].snr_loss_db.iloc[0])
    out["RateBitsPerfect"] = fmt(auto.loc[MATCHED].perfect_rate_bits, 2)
    out["RateBitsMatched"] = fmt(auto.loc[MATCHED].rate_bits, 2)
    out["RateBitsLinear"] = fmt(auto.loc[LINEAR].rate_bits, 2)
    out["RateGainMatchedVsLinear"] = fmt(auto.loc[LINEAR].snr_loss_db - auto.loc[MATCHED].snr_loss_db)
    out["RateGainRuleVsLinear"] = fmt(auto.loc[LINEAR].snr_loss_db - auto.loc[RULE].snr_loss_db)
    for tag, grid in (("Lte", LTE), ("NrOne", NR1)):
        med = wide[wide.grid == grid].groupby(["estimator", "snr_db"]).snr_loss_db.median()
        worse = [snr for snr in sorted(wide.snr_db.unique()) if med[(DFT, snr)] > med[(LINEAR, snr)]]
        stays = [snr for snr in worse if all(med[(DFT, t)] > med[(LINEAR, t)] for t in sorted(wide.snr_db.unique()) if t >= snr)]
        out[f"TransformWorseFrom{tag}"] = fmt(min(stays), 0)
    table_cells = wide[wide.profile.isin([STEAM, SHOP, AUTO]) & wide.snr_db.isin([5.0, 15.0, 25.0])]
    cell = ["grid", "profile", "snr_db"]
    gain = table_cells[table_cells.estimator == LINEAR].set_index(cell).snr_loss_db - table_cells[table_cells.estimator == MATCHED].set_index(cell).snr_loss_db
    out["RateGainMin"] = fmt(gain.min())
    out["RateGainMax"] = fmt(gain.max())
    mid = wide[wide.snr_db >= 5.0]
    for key, est in (("Linear", LINEAR), ("Matched", MATCHED), ("Rule", RULE)):
        g = mid[mid.estimator == est]
        out[f"RateLoss{key}MinWide"] = fmt(g.snr_loss_db.min())
        out[f"RateLoss{key}MaxWide"] = fmt(g.snr_loss_db.max())
    g = mid[is_prefix(mid.estimator)]
    out["RateLossPrefixMinWide"] = fmt(g.snr_loss_db.min())
    out["RateLossPrefixMaxWide"] = fmt(g.snr_loss_db.max())
    out["RatePredDevWienerMax"] = fmt(mid[mid.estimator.isin([MATCHED, RULE])].dev.max(), 2)
    out["RatePredDevLinearMax"] = fmt(mid[mid.estimator == LINEAR].dev.max(), 1)
    out["RateRuleVsMatchedMaxWide"] = fmt((mid[mid.estimator == RULE].set_index(["grid", "profile", "snr_db"]).snr_loss_db - mid[mid.estimator == MATCHED].set_index(["grid", "profile", "snr_db"]).snr_loss_db).max(), 2)
    order = [NEAREST, LINEAR, SPLINE, "transform", "prefix", RULE, MATCHED]
    labels = {NEAREST: "Nearest pilot", LINEAR: "Linear", SPLINE: "Cubic spline", "transform": "Transform domain", "prefix": "Wiener, prefix-wide", RULE: "Wiener, span rule", MATCHED: "Wiener, matched"}
    body = []
    for est in order:
        cells = []
        for grid in WIDE:
            for snr in (5.0, 15.0, 25.0):
                g = wide[(wide.grid == grid) & (wide.snr_db == snr)]
                if est == "prefix":
                    g = g[is_prefix(g.estimator)]
                elif est == "transform":
                    g = g[g.estimator.isin([DFT, "DFT least squares (ridge)"])]
                else:
                    g = g[g.estimator == est]
                cells.append(f"{g.snr_loss_db.median():.1f}")
        body.append(f"{labels[est]} & " + " & ".join(cells) + " \\\\")
    header = "Estimator & " + " & ".join("\\multicolumn{3}{c}{" + GSHORT[g] + "}" for g in WIDE) + " \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\nSNR (dB) & 5 & 15 & 25 & 5 & 15 & 25 & 5 & 15 & 25 \\\\"
    table("rate", "SNR loss caused by the estimation error. Loss relative to a perfectly known channel (dB), median over the ten factory profiles; on the NR type 2 map the transform-domain row is the tap fit of Section~\\ref{sec:exact}",
          "tab:rate", "l rrr rrr rrr", header, body, wide=True, tabcolsep=5)


def macros_from_mismatch(m: pd.DataFrame, out: dict) -> None:
    sub = m[m.profile.str.startswith("exponential")]

    def worst(design):
        return float(sub[sub.design == design].loss_db.max())

    def median(design):
        return float(sub[sub.design == design].loss_db.median())

    out["MisHalfWorst"] = fmt(worst("exponential x0.5"))
    out["MisQuarterWorst"] = fmt(worst("exponential x0.25"))
    out["MisDoubleWorst"] = fmt(worst("exponential x2"))
    out["MisDoubleMedian"] = fmt(median("exponential x2"))
    out["MisHalfMedian"] = fmt(median("exponential x0.5"))
    wide = sub[sub.grid.isin(WIDE)]
    out["MisUniFourMedianMin"] = fmt(min(wide[(wide.grid == g) & (wide.design == "uniform x4")].loss_db.median() for g in WIDE), 0)
    out["MisUniFourMedianMax"] = fmt(max(wide[(wide.grid == g) & (wide.design == "uniform x4")].loss_db.median() for g in WIDE), 0)
    out["MisUniSixteenMedian"] = fmt(wide[wide.design == "uniform x16"].loss_db.median(), 0)
    out["MisRuleHalfWorst"] = fmt(worst("span rule x0.5"))
    out["MisRuleHalfMedian"] = fmt(median("span rule x0.5"))
    out["MisRuleDoubleWorst"] = fmt(worst("span rule x2"))
    out["MisRuleDoubleMedian"] = fmt(median("span rule x2"))
    out["MisExpOneMax"] = fmt(float(sub[sub.design == "exponential x1"].loss_db.abs().max()), 2)
    paired = sub.pivot_table(index=["grid", "profile", "snr_db"], columns="design", values="loss_db")
    out["MisCases"] = str(len(paired))
    out["MisExpBetterHalf"] = str(int((paired["exponential x0.5"] < paired["span rule x0.5"]).sum()))
    out["MisExpBetterDouble"] = str(int((paired["exponential x2"] < paired["span rule x2"]).sum()))
    designs = ["exponential x0.25", "exponential x0.5", "exponential x2", "exponential x4", "span rule x0.5", "span rule x2", "uniform x4", "uniform x8", "uniform x16", "uniform to CP"]
    labels = {"exponential x0.25": "Exponential, 0.25", "exponential x0.5": "Exponential, 0.5", "exponential x2": "Exponential, 2", "exponential x4": "Exponential, 4",
              "span rule x0.5": "Span rule, 0.5", "span rule x2": "Span rule, 2",
              "uniform x4": "Uniform, 4", "uniform x8": "Uniform, 8", "uniform x16": "Uniform, 16", "uniform to CP": "Prefix-wide"}
    grids = WIDE + ["DVB-T2 8K, PP3 (spacing 6)"]
    gshort = dict(GSHORT)
    gshort["DVB-T2 8K, PP3 (spacing 6)"] = "DVB-T2 PP3"
    body = []
    for d in designs:
        cells = []
        for grid in grids:
            g = sub[(sub.grid == grid) & (sub.design == d)]
            cells.append(f"{g.loss_db.median():.1f} & {up(g.loss_db.max())}")
        body.append(f"{labels[d]} & " + " & ".join(cells) + " \\\\")
    header = " & \\multicolumn{2}{c}{" + "} & \\multicolumn{2}{c}{".join(gshort[g] for g in grids) + "} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nDesign & Med. & Max & Med. & Max & Med. & Max & Med. & Max \\\\"
    table("mismatch", "Loss of mismatched Wiener designs. Loss relative to the matched design (dB), median and maximum over six exponential channels per map with delay spreads from 20 ns to a quarter of the cyclic prefix and the SNRs 5, 15 and 25 dB; exponential design or span rule with the actual delay spread times the factor shown, uniform design over that multiple of the delay spread, or prefix-wide design",
          "tab:mismatch", "l cc cc cc cc", header, body, wide=True, tabcolsep=6)


def macros_from_ber(b: pd.DataFrame, out: dict, prefix: str, column: str) -> None:
    lte = b[(b.grid == LTE) & (b.profile == AUTO)]

    def ber(est, snr):
        return float(lte[(lte.estimator == est) & (lte.snr_db == snr)][column].iloc[0])

    def snr_at(est, target=1e-2):
        g = lte[lte.estimator == est].sort_values("snr_db")
        x, y = g.snr_db.to_numpy(), np.log10(g[column].to_numpy())
        return float(np.interp(np.log10(target), y[::-1], x[::-1]))

    prefix_name = lte[is_prefix(lte.estimator)].estimator.iloc[0]
    out[f"{prefix}LinearTwenty"] = f"{ber(LINEAR, 20):.4f}"
    out[f"{prefix}MatchedTwenty"] = f"{ber(MATCHED, 20):.4f}"
    out[f"{prefix}RuleTwenty"] = f"{ber(RULE, 20):.4f}"
    out[f"{prefix}SnrLinearAtOnePct"] = fmt(snr_at(LINEAR))
    out[f"{prefix}SnrMatchedAtOnePct"] = fmt(snr_at(MATCHED))
    out[f"{prefix}SnrRuleAtOnePct"] = fmt(snr_at(RULE))
    out[f"{prefix}SnrPrefixAtOnePct"] = fmt(snr_at(prefix_name))
    out[f"{prefix}SnrGainMatchedVsLinear"] = fmt(snr_at(LINEAR) - snr_at(MATCHED))
    out[f"{prefix}SnrGainRuleVsLinear"] = fmt(snr_at(LINEAR) - snr_at(RULE))
    mean = 10 ** (b.mc_error_db / 10)
    half = mean * (10 ** (b.mc_half_width_db / 10) - 1)
    out[f"{prefix}InsidePct"] = fmt(100 * float((abs(10 ** (b.exact_error_db / 10) - mean) <= half).mean()), 0)
    out[f"{prefix}Groups"] = str(b.groupby(["grid", "profile", "snr_db"]).ngroups)
    out[f"{prefix}MaxDevDb"] = fmt(float((b.mc_error_db - b.exact_error_db).abs().max()), 2)
    out[f"{prefix}Cells"] = str(len(b))
    if prefix == "Ber":
        out["BerDftThirty"] = f"{ber(DFT, 30):.4f}"
        out["BerMatchedThirty"] = f"{ber(MATCHED, 30):.4f}"


def macros_from_per_tone(t: pd.DataFrame, out: dict) -> None:
    def db(est, tone):
        g = t[t.estimator == est].sort_values("subcarrier")
        return 10 * np.log10(float(g.error.iloc[tone]))

    def tones_to_interior(est):
        g = t[t.estimator == est].sort_values("subcarrier")
        e = 10 * np.log10(g.error.to_numpy())
        interior = np.median(e[300:900])
        return next(i for i in range(600) if abs(e[i] - interior) < 1.0)

    out["EdgeDftFirst"] = fmt(db(DFT, 0))
    out["EdgeDftTones"] = str(tones_to_interior(DFT))
    out["EdgeMatchedFirst"] = fmt(db(MATCHED, 0))
    out["EdgeMatchedCentre"] = fmt(db(MATCHED, 600))
    out["EdgeMatchedTones"] = str(tones_to_interior(MATCHED))
    out["EdgeRuleFirst"] = fmt(db(RULE, 0))
    out["EdgeRuleCentre"] = fmt(db(RULE, 600))
    out["EdgeLinearLast"] = fmt(db(LINEAR, -1))
    lin = t[t.estimator == LINEAR].sort_values("subcarrier").error.to_numpy()[300:900]
    out["EdgeLinearOscMin"] = fmt(10 * np.log10(lin.min()))
    out["EdgeLinearOscMax"] = fmt(10 * np.log10(lin.max()))


def macros_from_nist(out: dict) -> None:
    """Numbers from the NIST processing statistics."""
    folder = RESULTS / "nist_profiles"
    names = {"steam_plant": "Steam", "machine_shop": "Shop", "automotive_plant": "Auto"}
    # E(S) in Table A.1 of NIST Technical Note 1951 for the three processed runs
    # (Tx2 2G Boiler Vpol run2, GBurgD3 2GHz TX2low vpol run1, AAPlantD1 2GHz TX1 vpol run3).
    reported = {"machine_shop": 64.9, "steam_plant": 35.3, "automotive_plant": 119.6}
    for key, short_name in names.items():
        st = pd.read_csv(folder / f"nist_profile_{key}_stats.csv").iloc[0]
        out[f"Nist{short_name}Records"] = grouped(st.records_used)
        out[f"Nist{short_name}RmsFifteen"] = fmt(st.rms_delay_spread_15db_grubbs_mean_ns)
        out[f"Nist{short_name}PeakToFloor"] = fmt(st.peak_to_floor_db_mean, 0)
        out[f"Nist{short_name}RmsProfile"] = fmt(st.average_profile_rms_delay_spread_ns, 0)
        out[f"Nist{short_name}ChipNs"] = fmt(1e3 / float(st.sample_rate_mhz) * float(st.samples_per_chip), 0)
        out[f"Nist{short_name}Reported"] = fmt(reported[key])


def table_measured_vs_exponential(r: pd.DataFrame, out: dict) -> None:
    """Error on the measured profiles against the exponential site profiles, NR type 1 and LTE, 15 dB."""
    sites = r[(r.profile_kind == "site") & (r.snr_db == 15.0)]
    pairs = [("NIST steam plant", "steam"), ("NIST machine shop", "shop"), ("NIST automotive plant", "automotive")]
    ests = [LINEAR, DFT, MATCHED, RULE]
    lines = []
    for prefix, label in pairs:
        for grid, gname in ((NR1, "NR type 1"), (LTE, "LTE CRS")):
            g = sites[sites.grid == grid]
            measured = g[g.profile.str.startswith(prefix + ", measured")]
            expo = g[g.profile.str.startswith(prefix + " (")]
            cells = []
            for est in ests:
                cells.append(f"{measured[measured.estimator == est].error_db.iloc[0]:.1f} & {expo[expo.estimator == est].error_db.iloc[0]:.1f}")
            lines.append(f"{label.capitalize()} ({measured.rms_delay_spread_ns.iloc[0]:.0f} / {expo.rms_delay_spread_ns.iloc[0]:.0f} ns) & {gname} & " + " & ".join(cells) + " \\\\")
    groups = {"Interp": [NEAREST, LINEAR, SPLINE], "Wiener": [MATCHED], "Dft": [DFT], "Rule": [RULE]}
    for gname, members in groups.items():
        vals = []
        for prefix, _ in pairs:
            for grid in WIDE:
                g = sites[sites.grid == grid]
                measured = g[g.profile.str.startswith(prefix + ", measured")]
                expo = g[g.profile.str.startswith(prefix + " (")]
                for est in members:
                    a, b = measured[measured.estimator == est], expo[expo.estimator == est]
                    if not a.empty and not b.empty:
                        vals.append(abs(float(a.error_db.iloc[0]) - float(b.error_db.iloc[0])))
                if gname == "Wiener":
                    a, b = measured[is_prefix(measured.estimator)], expo[is_prefix(expo.estimator)]
                    vals.append(abs(float(a.error_db.iloc[0]) - float(b.error_db.iloc[0])))
        out[f"MeasVsExp{gname}Max"] = fmt(max(vals), 2 if gname == "Interp" else 1)
    header = " & & \\multicolumn{2}{c}{Linear} & \\multicolumn{2}{c}{Transform} & \\multicolumn{2}{c}{Wiener, matched} & \\multicolumn{2}{c}{Wiener, span rule} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\nSite & Map & Meas. & Exp. & Meas. & Exp. & Meas. & Exp. & Meas. & Exp. \\\\"
    table("measured", "Error on the measured profiles and on their exponential counterparts. Error in dB at 15 dB SNR on the measured factory profiles (Meas.) and on the exponential profiles with the delay spreads reported by NIST for the sites (Exp.); the RMS delay spreads of the two profiles follow the site name",
          "tab:measured", "ll rr rr rr rr", header, lines, wide=True, tabcolsep=2.2)


def macros_from_cost(c: pd.DataFrame, out: dict) -> None:
    lte = c[c.grid == LTE].set_index("estimator")
    out["CostLinearMults"] = grouped(lte.loc[LINEAR].real_multiplications)
    out["CostWienerMults"] = grouped(lte.loc[MATCHED].real_multiplications)
    out["CostDftMults"] = grouped(lte.loc[DFT].real_multiplications)
    out["CostRatioWienerLinear"] = f"{lte.loc[MATCHED].real_multiplications / lte.loc[LINEAR].real_multiplications:.0f}"
    out["CostDenseMinUs"] = fmt(lte.dense_apply_us_per_symbol.min(), 0)
    out["CostDenseMaxUs"] = fmt(lte.dense_apply_us_per_symbol.max(), 0)
    wiener = lte[lte.index.str.startswith("Wiener")]
    out["CostWienerDesignMinMs"] = fmt(wiener.design_ms.min(), 0)
    out["CostWienerDesignMaxMs"] = fmt(wiener.design_ms.max(), 0)
    body = []
    for grid, gname in ((NR1, "NR type 1"), (LTE, "LTE CRS")):
        for _, row in c[c.grid == grid].iterrows():
            s = "n/a" if np.isnan(row.structured_apply_us_per_symbol) else f"{row.structured_apply_us_per_symbol:.0f}"
            body.append(f"{gname} & {short(row.estimator)} & {grouped(row.real_multiplications)} & {row.design_ms:.1f} & {row.dense_apply_us_per_symbol:.0f} & {s} \\\\")
    table("cost", "Cost of the estimators per OFDM symbol. Real multiplications of a straightforward implementation (Mult.), design time of the matrix, and measured application time per symbol as a stored matrix (Dense) and as a structured implementation where one exists (Struct.)",
          "tab:cost", "llrrrr", "Map & Estimator & Mult. & Design & Dense & Struct. \\\\\n & & & (ms) & (\\si{\\micro\\second}) & (\\si{\\micro\\second}) \\\\", body, tabcolsep=1.6, placement="b")


def setup_table() -> None:
    body = [
        "NR, DM-RS type 1 & 30 & 612 & 306 & 60 & 18.4 & 2.34 \\\\",
        "NR, DM-RS type 2 & 30 & 612 & 204 & 90 & 18.4 & 2.34 \\\\",
        "LTE, CRS port 0 & 15 & 1200 & 200 & 90 & 18.0 & 4.69 \\\\",
        "DVB-T2 PP1, GI 1/4 & 1.116 & 1024 & 342 & 3.3 & 1.14 & 224 \\\\",
        "DVB-T2 PP3, GI 1/8 & 1.116 & 1024 & 171 & 6.7 & 1.14 & 112 \\\\",
        "DVB-T2 PP5, GI 1/16 & 1.116 & 1024 & 86 & 13.3 & 1.14 & 56 \\\\",
        "DVB-T2 PP7, GI 1/128 & 1.116 & 1024 & 43 & 26.6 & 1.14 & 7 \\\\",
        "64-subcarrier link & 312.5 & 64 & 8 & 2500 & 20.0 & 0.8 \\\\",
    ]
    table("setup", "Grids and pilot maps of the study. DVB-T2 in 8K mode; subcarrier spacing, active subcarriers analysed, pilots, mean pilot spacing $F$, band $B$, and cyclic prefix (CP) or guard interval (GI)",
          "tab:setup", "lrrrrrr", "Grid and map & $\\Delta f$ (kHz) & $N$ & $K$ & $F$ (kHz) & $B$ (MHz) & CP (\\si{\\micro\\second}) \\\\", body, wide=True, tabcolsep=7)


def macros_from_app_check(out: dict) -> None:
    """Agreement of the browser application with the package, from results/app_check.json."""
    path = RESULTS / "app_check.json"
    if not path.exists():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["differences_beyond_tolerance"]:
        raise SystemExit("the check of the browser application reports differences")
    out["AppCheckCases"] = str(record["cases"])
    out["AppCheckNumbers"] = str(record["numbers_compared"])
    mantissa, exponent = f"{record['largest_absolute_difference']:.6e}".split("e")
    sign = "{-}" if int(exponent) < 0 else ""
    out["AppCheckBound"] = f"${up(float(mantissa), 1)}\\times 10^{{{sign}{abs(int(exponent))}}}$"


def adaptive_losses(a: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Loss in dB of each design relative to the matched design, mean error over the trials of a cell."""
    m = a.groupby(["grid", "profile", "snr_db", "n_symbols"])[["rule_estimated", "exponential_estimated", "profile_estimated", "profile_significant", "significant_taps"]].mean().reset_index()
    m = m.merge(ref, on=["grid", "profile", "snr_db"], suffixes=("", "_ref"))
    for c in ("rule_estimated", "exponential_estimated", "profile_estimated", "profile_significant", "significant_taps", "rule_true_statistics", "exponential_true_statistics", "prefix_wide", "linear"):
        m[c + "_loss"] = 10 * np.log10(m[c] / m.matched)
    return m


def macros_from_adaptive(a: pd.DataFrame, ref: pd.DataFrame, out: dict) -> None:
    """Self-configured designs: losses, estimation accuracy, separations, and the table."""
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "ofdmest" / "src"))
    _sys.path.insert(0, str(HERE))
    from ofdmest.adaptive import correlation_lags
    from common import grids as study_grids
    all_grids = study_grids()
    for label, word in ((LTE, "Lte"), (NR1, "Nr")):
        grid, pilots = all_grids[label]
        _, lag = correlation_lags(pilots, grid.spacing_hz)
        out[f"LagMHz{word}"] = fmt(lag * grid.spacing_hz / 1e6, 2)
    spreads = ref.rms_delay_spread_ns.to_numpy() * 1e-9
    coherence = 1.0 / (2 * np.pi * spreads) / 1e6
    out["CoherenceMinMHz"] = fmt(float(coherence.min()), 2)
    out["CoherenceMaxMHz"] = fmt(float(coherence.max()), 2)
    out["AdaptiveTrials"] = str(int(a.trial.max()) + 1)
    out["AdaptiveCells"] = str(len(ref))
    m = adaptive_losses(a, ref)
    words = {1: "One", 4: "Four", 16: "Sixteen", 64: "SixtyFour", 256: "TwoFiftySix"}
    for n, w in words.items():
        s = m[m.n_symbols == n]
        out[f"AdaptRuleMedian{w}"] = fmt(float(s.rule_estimated_loss.median()), 1)
        out[f"AdaptRuleMax{w}"] = fmt(float(s.rule_estimated_loss.max()), 1)
        extra = s.rule_estimated_loss - s.rule_true_statistics_loss
        out[f"AdaptRuleExtraMedian{w}"] = fmt(float(extra.median()), 1)
        out[f"AdaptRuleExtraMax{w}"] = fmt(float(extra.max()), 1)
        out[f"AdaptProfileMedian{w}"] = fmt(float(s.profile_estimated_loss.median()), 1)
        out[f"AdaptProfileMax{w}"] = fmt(float(s.profile_estimated_loss.max()), 1)
        out[f"AdaptExpMedian{w}"] = fmt(float(s.exponential_estimated_loss.median()), 1)
        out[f"AdaptExpMax{w}"] = fmt(float(s.exponential_estimated_loss.max()), 1)
        out[f"AdaptExpExtraMedian{w}"] = fmt(float((s.exponential_estimated_loss - s.exponential_true_statistics_loss).median()), 1)
        out[f"AdaptSigMedian{w}"] = fmt(float(s.profile_significant_loss.median()), 1)
        out[f"AdaptSigMax{w}"] = fmt(float(s.profile_significant_loss.max()), 1)
        out[f"AdaptExpBetterPct{w}"] = fmt(100 * float((s.exponential_estimated_loss < s.rule_estimated_loss).mean()), 0)
        out[f"AdaptExpBetterShare{w}"] = share(100 * float((s.exponential_estimated_loss < s.rule_estimated_loss).mean()))
    s = m[m.n_symbols == 1]
    out["AdaptProfileSigMedianOneBoth"] = fmt(0.5 * (float(s.profile_estimated_loss.median()) + float(s.profile_significant_loss.median())), 1)
    out["AdaptProfileMedianOneMin"] = fmt(float(s.groupby("snr_db").profile_estimated_loss.median().min()), 1)
    out["AdaptRuleMedianOneMin"] = fmt(float(s.groupby("snr_db").rule_estimated_loss.median().min()), 1)
    out["AdaptOracleMedian"] = fmt(float(m.drop_duplicates(["grid", "profile", "snr_db"]).rule_true_statistics_loss.median()), 1)
    out["AdaptOracleMax"] = fmt(float(m.rule_true_statistics_loss.max()), 1)
    once_all = m.drop_duplicates(["grid", "profile", "snr_db"])
    out["AdaptExpOracleMedian"] = fmt(float(once_all.exponential_true_statistics_loss.median()), 1)
    out["AdaptExpOracleMax"] = fmt(float(once_all.exponential_true_statistics_loss.max()), 1)
    high_sig = m[(m.n_symbols >= 16) & (m.snr_db >= 15.0)]
    out["AdaptSigHighMin"] = fmt(float(high_sig.profile_significant_loss.min()), 1)
    out["AdaptSigHighMax"] = fmt(float(high_sig.profile_significant_loss.max()), 1)
    for snr, w in ((5.0, "Five"), (25.0, "TwentyFive")):
        s = m[(m.n_symbols == 256) & (m.snr_db == snr)]
        out[f"AdaptRuleMedianLast{w}"] = fmt(float(s.rule_estimated_loss.median()), 1)
        out[f"AdaptProfileMedianLast{w}"] = fmt(float(s.profile_estimated_loss.median()), 1)
        out[f"AdaptSigMedianLast{w}"] = fmt(float(s.profile_significant_loss.median()), 1)
        out[f"AdaptExpMedianLast{w}"] = fmt(float(s.exponential_estimated_loss.median()), 2)
    high = m[(m.n_symbols >= 16) & (m.snr_db >= 15.0)]
    out["AdaptProfileHighMin"] = fmt(float(high.profile_estimated_loss.min()), 1)
    out["AdaptProfileHighMax"] = fmt(float(high.profile_estimated_loss.max()), 1)
    out["AdaptTapsMin"] = fmt(float(m[m.n_symbols >= 16].significant_taps_loss.min()), 1)
    out["AdaptTapsMax"] = fmt(float(m.significant_taps_loss.max()), 1)
    s16 = m[m.n_symbols == 16]
    s16_meas = s16[s16.profile.str.contains("measured")]
    out["AdaptExpMedianSixteenMeas"] = fmt(float(s16_meas.exponential_estimated_loss.median()), 1)
    out["AdaptRuleMedianSixteenMeas"] = fmt(float(s16_meas.rule_estimated_loss.median()), 1)
    out["AdaptSigMedianSixteenMeas"] = fmt(float(s16_meas.profile_significant_loss.median()), 1)
    out["AdaptExpMedianSixteenExp"] = fmt(float(s16[~s16.profile.str.contains("measured")].exponential_estimated_loss.median()), 1)
    one = m[m.n_symbols == 1]
    out["AdaptCombos"] = str(len(one))
    out["AdaptExpWorseThanPrefixOne"] = str(int((one.exponential_estimated_loss > one.prefix_wide_loss).sum()))
    meas = m[(m.n_symbols == 16) & m.profile.str.contains("measured")]
    out["AdaptRuleMeasuredMaxSixteen"] = fmt(float(meas.rule_estimated_loss.max()), 1)
    out["AdaptExpMeasuredMaxSixteen"] = fmt(float(meas.exponential_estimated_loss.max()), 1)
    expo = m[(m.n_symbols == 16) & ~m.profile.str.contains("measured")]
    out["AdaptRuleExpMaxSixteen"] = fmt(float(expo.rule_estimated_loss.max()), 1)
    out["AdaptExpExpMaxSixteen"] = fmt(float(expo.exponential_estimated_loss.max()), 1)
    a = a.copy()
    a["ratio"] = a.estimated_spread_ns / a.rms_delay_spread_ns
    a["snr_err"] = a.estimated_snr_db - a.snr_db
    for n, w in ((16, "Sixteen"), (1, "One")):
        s = a[a.n_symbols == n]
        out[f"SpreadRatioLow{w}"] = fmt(float(s.ratio.quantile(0.1)), 2)
        out[f"SpreadRatioHigh{w}"] = fmt(float(s.ratio.quantile(0.9)), 2)
        out[f"SnrErrLow{w}"] = fmt(float(s.snr_err.quantile(0.1)), 1)
        out[f"SnrErrHigh{w}"] = fmt(float(s.snr_err.quantile(0.9)), 1)
    meas_ratio = a[(a.n_symbols == 256) & a.profile.str.contains("automotive plant, measured")].ratio.median()
    out["SpreadRatioMeasuredAuto"] = fmt(float(meas_ratio), 2)
    body = []
    rows = [("rule_estimated_loss", "Span rule, estimated"), ("exponential_estimated_loss", "Exponential, estimated"), ("profile_estimated_loss", "Estimated profile"), ("profile_significant_loss", "Significant cells"), ("significant_taps_loss", "Significant taps")]
    for snr in (5.0, 15.0, 25.0):
        s = m[m.snr_db == snr]
        first = True
        for col, label in rows:
            cells = []
            for n in (1, 4, 16, 64, 256):
                v = s[s.n_symbols == n][col]
                cells.append(f"{fmt(float(v.median()), 1)} / {up(float(v.max()), 1)}")
            lead = f"{snr:.0f}" if first else ""
            first = False
            body.append(f"{lead} & {label} & " + " & ".join(cells) + " \\\\")
        once = s.drop_duplicates(["grid", "profile"])
        for col, label in (("rule_true_statistics_loss", "Span rule, true"), ("exponential_true_statistics_loss", "Exponential, true"), ("prefix_wide_loss", "Prefix-wide")):
            body.append(f" & {label} & \\multicolumn{{5}}{{c}}{{{fmt(float(once[col].median()), 1)} / {up(float(once[col].max()), 1)}, no estimate needed}} \\\\")
        if snr != 25.0:
            body.append("\\midrule")
    table("adaptive", "Designs configured from the pilots of earlier symbols. Loss relative to the matched design (dB), median / largest over the ten factory profiles on the NR type 1 and LTE maps, error averaged over " + out["AdaptiveTrials"] + " trials, $M$ earlier symbols with independent fading",
          "tab:adaptive", "rlccccc", "SNR (dB) & Design & $M = 1$ & 4 & 16 & 64 & 256 \\\\", body, wide=True, tabcolsep=3)


CODED_NAMES = [("linear (constant edges)", "Linear"), ("Wiener (uniform, prefix-wide)", "Wiener, prefix-wide"), ("Wiener (uniform, span rule)", "Wiener, span rule"), ("Wiener (exponential profile)", "Wiener, exponential"), ("Wiener (matched)", "Wiener, matched")]


def snr_at_bler(sub: pd.DataFrame, target: float = 0.1) -> float:
    """SNR at which the block error rate falls through ``target``, by interpolation of log BLER."""
    s = sub.sort_values("snr_db")
    x, y = s.snr_db.to_numpy(), s.bler.to_numpy()
    for i in range(len(x) - 1):
        if y[i] >= target > y[i + 1] and y[i + 1] > 0:
            t = (np.log10(y[i]) - np.log10(target)) / (np.log10(y[i]) - np.log10(y[i + 1]))
            return float(x[i] + t * (x[i + 1] - x[i]))
    raise SystemExit(f"block error rate does not cross {target} in the SNR range for {sub.estimator.iloc[0]}")


def coded_summary(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (grid, profile, modulation), g in c.groupby(["grid", "profile", "modulation"]):
        reference = snr_at_bler(g[g.estimator == "perfect channel"])
        for name, _ in CODED_NAMES:
            s = g[g.estimator == name].sort_values("snr_db")
            at = snr_at_bler(s)
            measure = float(np.interp(at, s.snr_db, s.measure_snr_loss_db))
            rows.append({"grid": grid, "profile": profile, "modulation": modulation, "estimator": name, "snr10": at, "coded_loss": at - reference, "measure_loss": measure})
    out = pd.DataFrame(rows)
    out["deviation"] = out.coded_loss - out.measure_loss
    return out


def macros_from_coded(c: pd.DataFrame, out: dict) -> None:
    """Coded link: SNR at 10 percent block error rate, its loss to the known channel, and the measure."""
    out["CodedCodewords"] = grouped(c.n_codewords.iloc[0])
    s = coded_summary(c)
    s.to_csv(RESULTS / "coded_summary.csv", index=False)
    piv = s.pivot_table(index=["grid", "profile", "modulation"], columns="estimator", values="snr10")
    gain_linear = piv["linear (constant edges)"] - piv["Wiener (uniform, span rule)"]
    gain_prefix = piv["Wiener (uniform, prefix-wide)"] - piv["Wiener (uniform, span rule)"]
    out["CodedGainLinearMin"] = fmt(float(gain_linear.min()), 1)
    out["CodedGainLinearMax"] = fmt(float(gain_linear.max()), 1)
    out["CodedGainPrefixMin"] = fmt(float(gain_prefix.min()), 1)
    out["CodedGainPrefixMax"] = fmt(float(gain_prefix.max()), 1)
    rule = s[s.estimator == "Wiener (uniform, span rule)"]
    matched = s[s.estimator == "Wiener (matched)"]
    out["CodedRuleLossMax"] = fmt(float(rule.coded_loss.max()), 1)
    out["CodedRuleLossMedian"] = fmt(float(rule.coded_loss.median()), 1)
    out["CodedMatchedLossMax"] = fmt(float(matched.coded_loss.max()), 1)
    out["CodedRuleVsMatchedMax"] = fmt(float((piv["Wiener (uniform, span rule)"] - piv["Wiener (matched)"]).max()), 2)
    expo = s[s.estimator == "Wiener (exponential profile)"]
    out["CodedExpLossMax"] = fmt(float(expo.coded_loss.max()), 1)
    out["CodedRuleVsExpMax"] = fmt(float((piv["Wiener (uniform, span rule)"] - piv["Wiener (exponential profile)"]).max()), 1)
    gain_linear_exp = piv["linear (constant edges)"] - piv["Wiener (exponential profile)"]
    out["CodedExpGainLinearMin"] = fmt(float(gain_linear_exp.min()), 1)
    out["CodedExpGainLinearMax"] = fmt(float(gain_linear_exp.max()), 1)
    gain_prefix_exp = piv["Wiener (uniform, prefix-wide)"] - piv["Wiener (exponential profile)"]
    out["CodedExpGainPrefixMin"] = fmt(float(gain_prefix_exp.min()), 1)
    out["CodedExpGainPrefixMax"] = fmt(float(gain_prefix_exp.max()), 1)
    out["CodedExpVsMatchedMax"] = fmt(float((piv["Wiener (exponential profile)"] - piv["Wiener (matched)"]).max()), 2)
    coded = s.pivot_table(index=["grid", "profile", "modulation"], columns="estimator", values="coded_loss")
    measure = s.pivot_table(index=["grid", "profile", "modulation"], columns="estimator", values="measure_loss")
    names = [name for name, _ in CODED_NAMES]
    flips, pairs, flip_gaps = 0, 0, []
    for k, first in enumerate(names):
        for second in names[k + 1:]:
            dc = coded[first] - coded[second]
            dm = measure[first] - measure[second]
            pairs += int(((dc.abs() > 1e-3) | (dm.abs() > 1e-3)).sum())
            flipped = (np.sign(dc) != np.sign(dm)) & (dc.abs() > 1e-3) & (dm.abs() > 1e-3)
            flips += int(flipped.sum())
            flip_gaps += list(dc[flipped].abs())
    out["CodedPairs"] = str(pairs)
    out["CodedFlips"] = str(flips)
    out["CodedFlipMaxDb"] = fmt(float(max(flip_gaps)) if flip_gaps else 0.0, 2)
    wiener = s[s.estimator != "linear (constant edges)"]
    out["CodedDevWienerAbsMax"] = fmt(float(wiener.deviation.abs().max()), 1)
    out["CodedDevLinearAbsMax"] = fmt(float(s[s.estimator == "linear (constant edges)"].deviation.abs().max()), 1)
    out["CodedDevMedian"] = fmt(float(s.deviation.median()), 1)
    out["CodedDevAbsMax"] = fmt(float(s.deviation.abs().max()), 1)
    out["CodedDevMin"] = fmt(float(s.deviation.min()), 1)
    out["CodedDevMax"] = fmt(float(s.deviation.max()), 1)
    out["CodedConfigs"] = str(len(piv))
    body = []
    for name, label in CODED_NAMES:
        e = s[s.estimator == name]
        cells = []
        for modulation in ("qpsk", "16qam"):
            m = e[e.modulation == modulation]
            cells += [f"{fmt(float(m.coded_loss.median()), 1)} ({down(float(m.coded_loss.min()), 1)} to {up(float(m.coded_loss.max()), 1)})", fmt(float(m.measure_loss.median()), 1)]
        cells.append(up(float(e.deviation.abs().max()), 1))
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    table("coded", "Coded link at a block error rate of 10 percent. SNR loss relative to the perfectly known channel (dB), median (range) over the six NIST profiles on the NR type 1 and LTE maps, the SNR loss of the link-level measure at the same SNR (median), and the largest difference between the two",
          "tab:coded", "lccccc", "& \\multicolumn{2}{c}{QPSK} & \\multicolumn{2}{c}{16-QAM} & \\\\\nEstimator & coded link & measure & coded link & measure & largest difference \\\\", body, wide=True, tabcolsep=6)


def macros_from_bundles(b: pd.DataFrame, out: dict) -> None:
    """NR type 1 within precoding bundles of 2 and 4 resource blocks."""
    for rbs, word in ((2, "Two"), (4, "Four")):
        s = b[b.resource_blocks == rbs]
        out[f"BundleBand{word}"] = fmt(float(s.band_mhz.iloc[0]), 2)
        for col, name in (("span_rule_loss_db", "Rule"), ("exponential_loss_db", "Exp"), ("prefix_wide_loss_db", "Prefix"), ("best_uniform_loss_db", "Best"), ("linear_loss_db", "Linear")):
            out[f"Bundle{name}Median{word}"] = fmt(float(s[col].median()), 1)
            out[f"Bundle{name}Max{word}"] = fmt(float(s[col].max()), 1)
        out[f"BundlePenaltyMedian{word}"] = fmt(float((s.matched_db - s.full_band_matched_db).median()), 1)


def macros_from_truncation(t: pd.DataFrame, out: dict) -> None:
    """Cost of truncating the designs where an exponential profile is 30, 40 or 50 dB below its peak."""
    def worst(cut: float, column: str = "exponential_truncated_loss_db", snr: float | None = None, upto: float | None = None) -> float:
        g = t[t.cut_db == cut]
        if snr is not None:
            g = g[g.snr_db == snr]
        if upto is not None:
            g = g[g.snr_db <= upto]
        return float(g[column].max())

    out["TruncExpThirtyToTenMax"] = fmt(worst(30.0, upto=10.0), 1)
    out["TruncExpThirtyFifteenMax"] = fmt(worst(30.0, snr=15.0), 1)
    out["TruncExpThirtyThirtyMax"] = fmt(worst(30.0, snr=30.0), 1)
    out["TruncRuleThirtyThirtyMax"] = fmt(worst(30.0, "rule_truncated_loss_db", snr=30.0), 1)
    out["TruncExpFortyMax"] = fmt(worst(40.0), 1)
    out["TruncExpFiftyMax"] = fmt(worst(50.0), 2)
    at30 = t[t.snr_db == 30.0]
    below = -10 * np.log10(at30.pilot_spacing_khz * 1e3 * at30.rms_delay_spread_ns * 1e-9 / 10 ** (at30.snr_db / 10))
    out["NoiseBelowPeakThirtyMin"] = fmt(float(below.min()), 0)
    out["NoiseBelowPeakThirtyMax"] = fmt(float(below.max()), 0)
    out["TruncProfiles"] = WORDS.get(t.profile.nunique(), str(t.profile.nunique()))


TF_DESIGNS = [
    ("average, span rule at the pilot SNR", "Averaging, span rule at the pilot SNR"),
    ("average, span rule at the combined SNR", "Averaging, span rule at the combined SNR"),
    ("average, prefix-wide at the combined SNR", "Averaging, prefix-wide"),
    ("average, exponential at the combined SNR", "Averaging, exponential"),
    ("average, matched at the combined SNR", "Averaging, matched"),
    ("time Wiener, span rule at the combined SNR", "Time Wiener, span rule at the combined SNR"),
    ("time Wiener, exponential at the combined SNR", "Time Wiener, exponential"),
    ("time Wiener, matched at the combined SNR", "Time Wiener, matched"),
]


def macros_from_timefreq(tf: pd.DataFrame, out: dict) -> None:
    """Time-frequency study: loss to the best linear estimator over the slot, and its table."""
    tf = tf.copy()
    tf["loss"] = 10 * np.log10(tf.error / tf.optimal_error)
    for speed, word in ((3.0, "Three"), (10.0, "Ten"), (30.0, "Thirty")):
        out[f"Doppler{word}"] = fmt(float(tf[tf.speed_kmh == speed].doppler_hz.iloc[0]), 0)
    first_zero = 2.404825557695773 / (2 * np.pi * float(tf[tf.speed_kmh == 3.0].doppler_hz.iloc[0]))
    out["CoherenceZeroMs"] = fmt(first_zero * 1e3, 0)
    out["SixteenWindowSeconds"] = fmt(16 * first_zero, 1)
    piv = tf.pivot_table(index=["profile", "dmrs_symbols", "speed_kmh", "snr_db"], columns="design", values="error")
    for step, word in (("average", "Avg"), ("time Wiener", "Wien")):
        rel = 10 * np.log10(piv[f"{step}, span rule at the combined SNR"] / piv[f"{step}, matched at the combined SNR"])
        out[f"TfRuleVsMatched{word}Median"] = fmt(float(rel.median()), 1)
        out[f"TfRuleVsMatched{word}Max"] = fmt(float(rel.max()), 1)
        rel_exp = 10 * np.log10(piv[f"{step}, exponential at the combined SNR"] / piv[f"{step}, matched at the combined SNR"])
        out[f"TfExpVsMatched{word}Median"] = fmt(float(rel_exp.median()), 1)
        out[f"TfExpVsMatched{word}Max"] = fmt(float(rel_exp.max()), 1)
    extra = 10 * np.log10(piv["average, span rule at the pilot SNR"] / piv["average, span rule at the combined SNR"])
    four = extra[extra.index.get_level_values("dmrs_symbols") == 4]
    out["TfPilotSnrExtraMax"] = fmt(float(four.max()), 1)
    out["TfPilotSnrExtraMedian"] = fmt(float(four.median()), 2)
    high = four[four.index.get_level_values("snr_db") >= 15.0]
    out["TfPilotSnrExtraHighMax"] = fmt(float(high.max()), 2)
    loss = tf.set_index(["profile", "dmrs_symbols", "speed_kmh", "snr_db", "design"]).loss
    def sel(design, speed, smax=30.0, qmin=2):
        s = loss.xs(design, level="design")
        s = s[(s.index.get_level_values("speed_kmh") == speed) & (s.index.get_level_values("snr_db") <= smax) & (s.index.get_level_values("dmrs_symbols") >= qmin)]
        return s
    out["TfAvgRuleSlowMaxToTwenty"] = fmt(float(sel("average, span rule at the combined SNR", 3.0, 20.0).max()), 1)
    out["TfAvgRuleSlowMax"] = fmt(float(sel("average, span rule at the combined SNR", 3.0).max()), 1)
    out["TfAvgMatchedTenMax"] = fmt(float(sel("average, matched at the combined SNR", 10.0).max()), 1)
    out["TfAvgMatchedThirtyMax"] = fmt(float(sel("average, matched at the combined SNR", 30.0).max()), 1)
    out["TfWienRuleThirtyMax"] = fmt(float(sel("time Wiener, span rule at the combined SNR", 30.0).max()), 1)
    out["TfWienMatchedThirtyMax"] = fmt(float(sel("time Wiener, matched at the combined SNR", 30.0).max()), 1)
    out["TfWienRuleSlowMax"] = fmt(float(sel("time Wiener, span rule at the combined SNR", 3.0).max()), 1)
    out["TfAvgExpSlowMaxToTwenty"] = fmt(float(sel("average, exponential at the combined SNR", 3.0, 20.0).max()), 1)
    out["TfWienExpThirtyMax"] = fmt(float(sel("time Wiener, exponential at the combined SNR", 30.0).max()), 1)
    rel = 10 * np.log10(piv["average, exponential at the combined SNR"] / piv["average, span rule at the combined SNR"])
    out["TfExpBetterThanRulePct"] = fmt(100 * float((rel < 0).mean()), 0)
    out["TfExpBetterThanRuleShare"] = share(100 * float((rel < 0).mean()))
    out["TfExpVsMatchedMedianMax"] = fmt(max(out["TfExpVsMatchedAvgMedian"].raw, out["TfExpVsMatchedWienMedian"].raw), 2)
    body = []
    for design, label in TF_DESIGNS:
        cells = []
        for speed in (3.0, 10.0, 30.0):
            s = sel(design, speed)
            cells += [fmt(float(s.median()), 1), up(float(s.max()), 1)]
        body.append(f"{label} & " + " & ".join(cells) + " \\\\")
    table("timefreq", "Two-step time-frequency estimators over an NR slot. Loss relative to the best linear estimator over the slot (dB), median and maximum over the six NIST profiles, SNRs of 0 to 30~dB and two to four DM-RS symbols, NR type 1 grid, terminal speed 3, 10 or 30~km/h",
          "tab:timefreq", "lrrrrrr", "& \\multicolumn{2}{c}{3 km/h} & \\multicolumn{2}{c}{10 km/h} & \\multicolumn{2}{c}{30 km/h} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nDesign & Med. & Max & Med. & Max & Med. & Max \\\\", body, wide=True, tabcolsep=6)


def main() -> None:
    out = {}
    test_count = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "ofdmest" / "tests")], capture_output=True, text=True, cwd=ROOT / "ofdmest")
    out["TestCount"] = str(sum(1 for line in test_count.stdout.splitlines() if "::" in line))
    macros_from_validation(pd.read_csv(RESULTS / "validation.csv"), out)
    regime = pd.read_csv(RESULTS / "regime.csv")
    macros_from_regime(regime, out)
    macros_from_nist(out)
    table_measured_vs_exponential(regime, out)
    macros_from_span(pd.read_csv(RESULTS / "span.csv"), out)
    macros_from_curves(pd.read_csv(RESULTS / "span_curves.csv"), pd.read_csv(RESULTS / "span.csv"), out)
    macros_from_choice(pd.read_csv(RESULTS / "spread_choice.csv"), out)
    macros_from_rate(pd.read_csv(RESULTS / "rate.csv"), out)
    macros_from_mismatch(pd.read_csv(RESULTS / "mismatch.csv"), out)
    macros_from_ber(pd.read_csv(RESULTS / "ber.csv"), out, "Ber", "qpsk_ber")
    macros_from_ber(pd.read_csv(RESULTS / "ber_16qam.csv"), out, "BerSixteen", "ber")
    out["BerEitherMaxDevDb"] = fmt(max(out["BerMaxDevDb"].raw, out["BerSixteenMaxDevDb"].raw), 2)
    macros_from_per_tone(pd.read_csv(RESULTS / "per_tone.csv"), out)
    macros_from_cost(pd.read_csv(RESULTS / "cost.csv"), out)
    macros_from_app_check(out)
    macros_from_adaptive(pd.read_csv(RESULTS / "adaptive.csv"), pd.read_csv(RESULTS / "adaptive_reference.csv"), out)
    macros_from_timefreq(pd.read_csv(RESULTS / "timefreq.csv"), out)
    macros_from_coded(pd.read_csv(RESULTS / "coded.csv"), out)
    macros_from_bundles(pd.read_csv(RESULTS / "bundles.csv"), out)
    macros_from_truncation(pd.read_csv(RESULTS / "truncation.csv"), out)
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "ofdmest" / "src" / "ofdmest" / "__init__.py").read_text(encoding="utf-8"))
    out["PackageVersion"] = version.group(1)
    directed(out)
    setup_table()
    lines = [f"\\newcommand{{\\{k}}}{{{minus(v)}}}" for k, v in sorted(out.items())]
    (TABLES / "numbers.tex").write_text("% Generated by experiments/make_tables.py from the result files. Do not edit.\n" + "\n".join(lines) + "\n")
    if PAPER.exists():
        text = "".join(t.read_text(encoding="utf-8") for t in PAPER.glob("*.tex"))
        used = set(re.findall(r"\\([A-Z][A-Za-z]+)\{\}", text))
        missing = sorted(used - set(out))
        if missing:
            raise SystemExit(f"macros used in the paper but not generated: {missing}")
        unused = sorted(set(out) - used)
        print(f"{len(used)} macros used in the paper, {len(unused)} generated but not used")
    print(f"wrote {TABLES / 'numbers.tex'} with {len(out)} macros and {len(list(TABLES.glob('*.tex'))) - 1} tables")


if __name__ == "__main__":
    main()
