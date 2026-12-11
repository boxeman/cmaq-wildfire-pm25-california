"""Generate revision diagnostics from the frozen reproducibility package."""
import hashlib
import importlib.util
import json
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="Directory for recalculated metrics and figures")
parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent / "cmaq-wildfire-pm25-california",
                    help="Path to the unpacked frozen reproducibility package")
args = parser.parse_args()
repo = args.repo.resolve()
output = args.output
output.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location(
    "original_stats", repo / "descriptive_threshold_tables/recalculate_descriptive_threshold_tables.py"
)
original_stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original_stats)
raw = pd.read_csv(original_stats.DATA, low_memory=False)
hard, pairs = original_stats.prepare()
assert len(hard) == 187069 and len(pairs) == 187051
assert not pairs.duplicated(["site_id", "date"]).any()
audit = {
    "sha256": hashlib.sha256(original_stats.DATA.read_bytes()).hexdigest(),
    "frozen_sites": int(raw.site_id.nunique()),
    "primary_sites": int(pairs.site_id.nunique()),
    "moderate_mae": float(pairs.loc[pairs.observed_pm25.between(12, 35, inclusive="left"), "error"].abs().mean()),
    "quarantined": len(hard) - len(pairs),
    "cases": {},
}
lags = range(-3, 4)
pooled_rows, event_rows = [], []
for analysis, data in [("all_eligible", hard), ("restricted_557", pairs)]:
    modeled = data.set_index(["site_id", "date"]).cmaq_total_pm25
    aligned = data[["site_id", "date", "observed_pm25"]].copy()
    for lag in lags:
        key = pd.MultiIndex.from_arrays([aligned.site_id, aligned.date - pd.Timedelta(days=lag)])
        aligned[lag] = modeled.reindex(key).to_numpy()
        paired = aligned.dropna(subset=[lag])
        obs, mod = paired.observed_pm25, paired[lag]
        error = mod - obs
        row = dict(analysis=analysis, lag=lag, n=len(paired), r=obs.corr(mod),
                   mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()))
        for threshold in (12, 35):
            a, b = obs >= threshold, mod >= threshold
            row[f"f1_{threshold}"] = 2 * (a & b).sum() / (a.sum() + b.sum())
        pooled_rows.append(row)
    common = aligned.dropna(subset=list(lags))
    for threshold in (12, 35):
        eligible = common.loc[common.observed_pm25 >= threshold]
        for lag in lags:
            obs, mod = eligible.observed_pm25, eligible[lag]
            error = mod - obs
            event_rows.append(dict(analysis=analysis, threshold=threshold, lag=lag, n=len(eligible),
                                   sites=eligible.site_id.nunique(), r=obs.corr(mod), mb=error.mean(),
                                   mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()),
                                   sensitivity=(mod >= threshold).mean()))
pd.DataFrame(pooled_rows).to_csv(output / "Table_S9_pooled_lag.csv", index=False)
pd.DataFrame(event_rows).to_csv(output / "Table_S10_event_lag.csv", index=False)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
case_groups = {fire: hard.loc[(hard.fire_name == fire) & hard.fire_window_tag]
               for fire in ("Klamath", "Rim")}
assert [len(g) for g in case_groups.values()] == [958, 3611]
max_pm = max(g[["observed_pm25", "cmaq_total_pm25"]].max().max() for g in case_groups.values())
limit = 25 * np.ceil(max_pm / 25)
for fire, group in case_groups.items():
    daily = group.groupby("date")[["observed_pm25", "cmaq_total_pm25", "cmaq_fire_pm25"]].mean()
    period = pd.date_range(group.date.min(), group.date.max())
    daily = daily.reindex(period)
    audit["cases"][fire] = dict(n=len(group), sites=int(group.site_id.nunique()),
                               first=str(group.date.min().date()), last=str(group.date.max().date()),
                               max_distance=float(group.distance_to_fire_km.max()))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), gridspec_kw={"width_ratios": [1.45, 1]},
                             constrained_layout=True)
    for field, name, color, style in [
        ("observed_pm25", "AQS observed", "#202020", "-"),
        ("cmaq_total_pm25", "CMAQ total", "#b54720", "-"),
        ("cmaq_fire_pm25", "CMAQ fire-only", "#25617d", "--"),
    ]:
        axes[0].plot(daily.index, daily[field], label=name, color=color, linestyle=style, lw=1.25)
    axes[0].set(title=f"a  {fire} daily means", ylabel="Daily mean PM₂.₅ (µg m⁻³)")
    axes[0].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    axes[1].scatter(group.observed_pm25, group.cmaq_total_pm25, s=8, alpha=.32, c="#25617d", linewidths=0)
    axes[1].plot([0, limit], [0, limit], "--", color=".35", lw=1)
    lower = min(0, group.cmaq_total_pm25.min())
    axes[1].set(xlim=(lower, limit), ylim=(lower, limit), xlabel="AQS PM₂.₅ (µg m⁻³)",
                ylabel="CMAQ total PM₂.₅ (µg m⁻³)", title=f"b  Paired site-days (n = {len(group):,})",
                aspect="equal")
    fig.savefig(output / f"{fire}.png", dpi=450)
    plt.close(fig)

sites = hard.groupby("site_id")[["latitude", "longitude"]].median()
fig, ax = plt.subplots(figsize=(5.4, 4.6), constrained_layout=True)
ax.scatter(sites.longitude, sites.latitude, s=13, color="#25617d", alpha=.8)
ax.set(title=f"AQS sites in the all-eligible paired dataset (n = {len(sites)})",
       xlabel="Longitude (degrees east)", ylabel="Latitude (degrees north)")
ax.set_aspect(1 / np.cos(np.deg2rad(sites.latitude.median())))
ax.grid(alpha=.2)
fig.savefig(output / "AQS_sites.png", dpi=450)
plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(7.6, 5.7), sharex=True, constrained_layout=True)
year_means = hard.groupby("year")[["observed_pm25", "cmaq_total_pm25", "error"]].mean()
years = year_means.index
axes[0].plot(years, year_means.observed_pm25, "o-", label="AQS observed", color="#222222")
axes[0].plot(years, year_means.cmaq_total_pm25, "o-", label="CMAQ total", color="#b54720")
axes[0].set_ylabel("a  Mean PM₂.₅\n(µg m⁻³)")
axes[0].legend(frameon=False, ncols=2)
for ax, values, label in [
    (axes[1], year_means.error, "b  Mean bias\n(µg m⁻³)"),
    (axes[2], 100 * year_means.error / year_means.observed_pm25, "c  Normalized\nmean bias (%)"),
]:
    ax.plot(years, values, "o-", color="#25617d")
    ax.axhline(0, color=".5", lw=.7)
    ax.set_ylabel(label)
axes[2].set(xticks=years, xlabel="Fire-season year")
fig.savefig(output / "Annual_uncapped.png", dpi=400)
plt.close(fig)

fig, axes = plt.subplots(3, 4, figsize=(8, 6.5), sharex=True, sharey=True, constrained_layout=True)
for ax, (year, data) in zip(axes.flat, hard.groupby("year")):
    ax.scatter(data.observed_pm25, data.cmaq_total_pm25, s=2, alpha=.14, color="#25617d", linewidths=0,
               rasterized=True)
    ax.plot([0, 6000], [0, 6000], "--", color=".4", linewidth=.6)
    ax.set(xscale="symlog", yscale="symlog", xlim=(0, 6000), ylim=(0, 6000), title=str(year))
axes.flat[-1].set_visible(False)
fig.supxlabel("AQS daily PM₂.₅ (µg m⁻³)")
fig.supylabel("CMAQ total daily PM₂.₅ (µg m⁻³)")
fig.savefig(output / "Annual_scatter_uncapped.png", dpi=400)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.8), constrained_layout=True)
groups = [hard.loc[hard.regime == name, "error"] for name in original_stats.REGIMES]
ax.boxplot(groups, showfliers=False, showmeans=True)
for i, name in enumerate(original_stats.REGIMES, 1):
    extreme = hard.loc[(hard.regime == name) & (hard.cmaq_total_pm25 > 557), "error"]
    ax.scatter(np.full(len(extreme), i), extreme, c="#b54720", s=18, zorder=3,
               label="Flagged CMAQ totals >557" if i == 1 else None)
ax.set(xticks=[1, 2, 3], xticklabels=["Background (<12)", "Moderate (12 to <35)", "High (≥35)"],
       xlabel="Observed PM₂.₅ regime (µg m⁻³)", ylabel="CMAQ minus observed (µg m⁻³)")
ax.set_yscale("symlog", linthresh=10)
ax.axhline(0, color=".55", lw=.7)
ax.legend(frameon=False)
fig.savefig(output / "Regime_error_uncapped.png", dpi=400)
plt.close(fig)

pred = pd.read_csv(repo / "leakage_resistant_rerun/untouched_test_predictions.csv")
fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.25), constrained_layout=True, sharex=True, sharey=True)
low = float(pred[["error", "predicted_error_ug_m3"]].min().min())
high = float(pred[["error", "predicted_error_ug_m3"]].max().max())
extent = (low, high, low, high)
norm = LogNorm(vmin=1)
hexes = []
for ax, (name, data) in zip(axes, [
    ("Background (<12)", pred[pred.observed_pm25 < 12]),
    ("Moderate (12 to <35)", pred[pred.observed_pm25.between(12, 35, inclusive="left")]),
    ("High (≥35)", pred[pred.observed_pm25 >= 35]),
]):
    mesh = ax.hexbin(data.error, data.predicted_error_ug_m3, gridsize=42, extent=extent,
                     mincnt=1, norm=norm, cmap="viridis")
    hexes.append(mesh)
    ax.plot([low, high], [low, high], "--", color=".5", lw=.8)
    ax.set(title=f"{name}\nn = {len(data):,}", xlabel="Actual error (µg m⁻³)")
norm.vmax = max(max(mesh.get_array()) for mesh in hexes)
axes[0].set_ylabel("Predicted error (µg m⁻³)")
fig.colorbar(hexes[0], ax=axes, label="Observations per hexagon")
fig.savefig(output / "RF_regimes.png", dpi=450)
plt.close(fig)
(output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
