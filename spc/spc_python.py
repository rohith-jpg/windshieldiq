"""SPC and quality analysis in Python.

- I-MR chart for tempering furnace temperature (per line)
- p-chart for daily defect rate (plant level)
- Pp / Ppk (overall sigma) for each process variable and line; within-shift Cp/Cpk is in capability_study.py
- Pareto chart of defect types
- Out-of-control event list

Outputs go to output/spc/.  Run:  python spc/spc_python.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402
OUT = ROOT / "output" / "spc"

# Spec limits (LSL, USL) per variable, simulated engineering specs
SPECS = {
    "furnace_temp_C": (628, 652),
    "bend_time_s": (35.5, 40.5),
    "autoclave_pressure_bar": (11.2, 12.8),
    "coating_thickness_nm": (80, 90),
}


def imr_chart(series, title, path):
    x = series.values
    mr = np.abs(np.diff(x))
    mr_bar = mr.mean()
    center = x.mean()
    ucl, lcl = center + 2.66 * mr_bar, center - 2.66 * mr_bar
    ooc = np.where((x > ucl) | (x < lcl))[0]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(x, lw=0.8, color="#33658a")
    ax[0].scatter(ooc, x[ooc], color="#d1495b", s=12, zorder=3, label="Out of control")
    for v, ls in [(center, "-"), (ucl, "--"), (lcl, "--")]:
        ax[0].axhline(v, color="#555", ls=ls, lw=0.8)
    ax[0].set_title(f"I chart – {title}")
    ax[0].legend(loc="upper left")
    ax[1].plot(range(1, len(x)), mr, lw=0.8, color="#55828b")
    ax[1].axhline(mr_bar, color="#555", lw=0.8)
    ax[1].axhline(3.267 * mr_bar, color="#555", ls="--", lw=0.8)
    ax[1].set_title("Moving range")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return center, ucl, lcl, ooc


def cp_cpk(x, lsl, usl):
    mu, sd = x.mean(), x.std(ddof=1)
    return (usl - lsl) / (6 * sd), min(usl - mu, mu - lsl) / (3 * sd)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    con = get_engine()
    meas = pd.read_sql("SELECT * FROM process_measurements", con, parse_dates=["ts"])
    insp = pd.read_sql("""SELECT i.*, p.line, p.shift, p.prod_date FROM inspections i
                          JOIN parts p ON p.barcode = i.barcode""", con)
    insp = insp.drop_duplicates("barcode")

    # 1) I-MR per line for furnace temperature
    events = []
    for line, g in meas[meas.variable == "furnace_temp_C"].groupby("line"):
        g = g.sort_values("ts")
        safe = line.replace(" ", "_").replace("-", "")
        c, u, l, ooc = imr_chart(g.value.reset_index(drop=True), f"Furnace temp (°C), {line}",
                                 OUT / f"imr_furnace_{safe}.png")
        for i in ooc:
            r = g.iloc[i]
            events.append((r["ts"], line, int(r["shift"]), "furnace_temp_C", r["value"], round(u, 2), round(l, 2)))
    events = pd.DataFrame(events, columns=["ts", "line", "shift", "variable", "value", "UCL", "LCL"])
    events.to_csv(OUT / "out_of_control_events.csv", index=False)

    # 2) p-chart: daily defect rate, one panel per line
    p_bar = (insp.result != "PASS").mean()
    lines = sorted(insp.line.unique())
    fig, axes = plt.subplots(len(lines), 1, figsize=(11, 2.6 * len(lines)), sharex=True)
    all_daily, out_days = [], {}
    for ax, line in zip(axes, lines):
        g = insp[insp.line == line]
        daily = g.groupby("prod_date").agg(n=("result", "size"),
                                           defects=("result", lambda s: (s != "PASS").sum()))
        daily["p"] = daily.defects / daily.n
        pl = daily.defects.sum() / daily.n.sum()
        daily["UCL"] = pl + 3 * np.sqrt(pl * (1 - pl) / daily.n)
        daily["LCL"] = (pl - 3 * np.sqrt(pl * (1 - pl) / daily.n)).clip(lower=0)
        out = daily[daily.p > daily.UCL]
        out_days[line] = list(out.index)
        ax.plot(daily.index, daily.p, marker="o", ms=3, color="#33658a")
        ax.plot(daily.index, daily.UCL, "--", color="#555", lw=0.8)
        ax.axhline(pl, color="#555", lw=0.8)
        ax.scatter(out.index, out.p, color="#d1495b", zorder=3)
        ax.set_title(f"p-chart – daily defect rate, {line}", fontsize=10)
        all_daily.append(daily.assign(line=line))
    axes[-1].tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "p_chart_daily_defect_rate.png", dpi=130)
    plt.close(fig)
    pd.concat(all_daily).to_csv(OUT / "p_chart_daily.csv")
    out = pd.Series(out_days)

    # 3) Cp / Cpk
    cap = []
    for (line, var), g in meas.groupby(["line", "variable"]):
        lsl, usl = SPECS[var]
        cp, cpk = cp_cpk(g.value, lsl, usl)
        cap.append((line, var, round(g.value.mean(), 2), round(g.value.std(), 3), round(cp, 2), round(cpk, 2)))
    cap = pd.DataFrame(cap, columns=["line", "variable", "mean", "std", "Pp", "Ppk"])
    cap.to_csv(OUT / "capability_cp_cpk.csv", index=False)

    # 4) Pareto of defect types
    defects = insp[insp.result != "PASS"].defect_type.value_counts()
    cum = defects.cumsum() / defects.sum() * 100
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(defects.index, defects.values, color="#33658a")
    ax2 = ax.twinx()
    ax2.plot(defects.index, cum.values, color="#d1495b", marker="o")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative %")
    ax.set_ylabel("Defect count")
    ax.set_title("Pareto – defect types")
    fig.tight_layout()
    fig.savefig(OUT / "pareto_defects.png", dpi=130)
    plt.close(fig)
    pd.DataFrame({"count": defects, "cum_pct": cum.round(1)}).to_csv(OUT / "pareto_defects.csv")

    # Defect rate by line and shift (for the dashboard + 8D)
    by = insp.assign(defect=insp.result != "PASS").groupby(["line", "shift"]).defect.mean().unstack()
    (by * 100).round(2).to_csv(OUT / "defect_rate_by_line_shift_pct.csv")

    print(f"Out-of-control furnace readings: {len(events)} "
          f"({events.line.value_counts().to_dict()})")
    print("Days above p-chart UCL by line:", {k: v for k, v in out.items() if v})
    print(f"Plant defect rate: {p_bar:.2%}")
    print("Lowest Ppk:")
    print(cap.sort_values('Ppk').head(4).to_string(index=False))
    print("Top defects:", defects.head(3).to_dict())


if __name__ == "__main__":
    run()
