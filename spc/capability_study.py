"""Process capability study (the same report Minitab's "Capability Analysis > Normal" produces).

For every line x process variable:
- Within-subgroup sigma (subgroups = the 8 readings of one shift, sigma = R-bar / d2) -> Cp, Cpk
- Overall sigma (all readings) -> Pp, Ppk
- Anderson-Darling normality test
- Expected parts per million outside spec, from the overall fit
Plus a Minitab-style report chart for Tempering Pre-Assembly L2 furnace temperature,
before and after removing the 19-23 Nov drift.

Run:  python spc/capability_study.py      (after run_all.py)
Outputs: output/spc/capability_study.csv, output/spc/capability_report_tempering_L2.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402
from spc.spc_python import SPECS  # noqa: E402

OUT = ROOT / "output" / "spc"
D2 = {8: 2.847}   # control-chart constant for subgroup size 8
DRIFT = ("2026-11-19", "2026-11-23")


def study(df, lsl, usl):
    x = df.value.to_numpy()
    groups = df.groupby(["day", "shift"]).value
    sizes = groups.size()
    r_bar = groups.agg(lambda g: g.max() - g.min())[sizes == 8].mean()
    s_within = r_bar / D2[8]
    s_overall = x.std(ddof=1)
    mu = x.mean()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        ad = stats.anderson(x, dist="norm")
    ppm = (stats.norm.cdf(lsl, mu, s_overall) + stats.norm.sf(usl, mu, s_overall)) * 1e6
    return {
        "n": len(x), "mean": mu, "sigma_within": s_within, "sigma_overall": s_overall,
        "Cp": (usl - lsl) / (6 * s_within), "Cpk": min(usl - mu, mu - lsl) / (3 * s_within),
        "Pp": (usl - lsl) / (6 * s_overall), "Ppk": min(usl - mu, mu - lsl) / (3 * s_overall),
        "AD_stat": ad.statistic, "AD_normal_at_5pct": bool(ad.statistic < ad.critical_values[2]),
        "ppm_out_of_spec": ppm,
    }


def report_chart(sub, lsl, usl, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (title, d) in zip(axes, [("All 30 days", sub),
                                     ("Excluding 19–23 Nov drift", sub[~sub.day.between(*DRIFT)])]):
        r = study(d, lsl, usl)
        ax.hist(d.value, bins=30, density=True, color="#7FB7BE", edgecolor="white")
        xs = np.linspace(lsl - 14, usl + 6, 300)
        ax.set_xlim(lsl - 14, usl + 6)
        ax.plot(xs, stats.norm.pdf(xs, r["mean"], r["sigma_overall"]), color="#14213D", lw=2, label="Overall fit")
        ax.plot(xs, stats.norm.pdf(xs, r["mean"], r["sigma_within"]), color="#1F7A8C", lw=1.5, ls="--",
                label="Within fit")
        for v, lab in ((lsl, "LSL"), (usl, "USL")):
            ax.axvline(v, color="#C0392B", lw=1.5)
            ax.annotate(f"{lab} {v}", (v, 0), xytext=(3, 4), textcoords="offset points", color="#C0392B",
                        fontsize=9, xycoords=("data", "axes fraction"))
        ax.set_title(title, loc="left", fontsize=11, color="#14213D")
        ax.set_xlabel("Furnace temperature (°C)")
        ax.text(0.02, 0.97, f"Cp {r['Cp']:.2f}   Cpk {r['Cpk']:.2f}\nPp {r['Pp']:.2f}   Ppk {r['Ppk']:.2f}\n"
                f"PPM out of spec {r['ppm_out_of_spec']:,.0f}", transform=ax.transAxes, va="top",
                fontsize=9, family="monospace",
                bbox=dict(boxstyle="round", facecolor="white", edgecolor="#E3E8EE"))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Process capability – Tempering Pre-Assembly L2 furnace temperature (spec 628–652 °C)",
                 x=0.01, ha="left", fontsize=12, color="#14213D")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_sql("SELECT ts, line, shift, variable, value FROM process_measurements", get_engine())
    m["day"] = m.ts.str[:10]
    rows = []
    for (line, var), g in m.groupby(["line", "variable"]):
        lsl, usl = SPECS[var]
        rows.append({"line": line, "variable": var, "LSL": lsl, "USL": usl, **study(g, lsl, usl)})
    res = pd.DataFrame(rows).round(3).sort_values("Ppk")
    res.to_csv(OUT / "capability_study.csv", index=False)
    sub = m[(m.line == "Tempering Pre-Assembly L2") & (m.variable == "furnace_temp_C")]
    report_chart(sub, *SPECS["furnace_temp_C"], OUT / "capability_report_tempering_L2.png")
    after = study(sub[~sub.day.between(*DRIFT)], *SPECS["furnace_temp_C"])
    print(res[["line", "variable", "Cp", "Cpk", "Pp", "Ppk", "ppm_out_of_spec"]].head(5).to_string(index=False))
    print(f"Tempering L2 furnace without the drift: Cpk {after['Cpk']:.2f}, Ppk {after['Ppk']:.2f}")


if __name__ == "__main__":
    run()
