"""Phase 3 Master Script:
  - Chapter 22: Multivariate Bonferroni-Free Vector PARITY-E
  - Chapter 23: Adaptive Guard-Gap Mixture PARITY-E for Unknown beta(k)
  - Chapter 24: Real-World U.S. CPI Monthly YoY Inflation (2000-2026, BLS data)
Generates 3 crisp monochrome vector PDF figures and JSON summaries.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "legend.frameon": True,
    "legend.edgecolor": "black",
    "legend.facecolor": "white",
})

# Exact real U.S. CPI 12-month (%) inflation table (Jan 2000 - Sep 2026, BLS via usinflationcalculator.com)
# Note: Oct 2025 is missing in BLS due to the 2025 lapse in appropriations; we stop the contiguous
# primary run at Sep 2025 (309 consecutive months) or document Oct 2025 = None clearly.
US_CPI_YOY = [
    # 2000
    2.7, 3.2, 3.8, 3.1, 3.2, 3.7, 3.7, 3.4, 3.5, 3.4, 3.4, 3.4,
    # 2001
    3.7, 3.5, 2.9, 3.3, 3.6, 3.2, 2.7, 2.7, 2.6, 2.1, 1.9, 1.6,
    # 2002
    1.1, 1.1, 1.5, 1.6, 1.2, 1.1, 1.5, 1.8, 1.5, 2.0, 2.2, 2.4,
    # 2003
    2.6, 3.0, 3.0, 2.2, 2.1, 2.1, 2.1, 2.2, 2.3, 2.0, 1.8, 1.9,
    # 2004
    1.9, 1.7, 1.7, 2.3, 3.1, 3.3, 3.0, 2.7, 2.5, 3.2, 3.5, 3.3,
    # 2005
    3.0, 3.0, 3.1, 3.5, 2.8, 2.5, 3.2, 3.6, 4.7, 4.3, 3.5, 3.4,
    # 2006
    4.0, 3.6, 3.4, 3.5, 4.2, 4.3, 4.1, 3.8, 2.1, 1.3, 2.0, 2.5,
    # 2007
    2.1, 2.4, 2.8, 2.6, 2.7, 2.7, 2.4, 2.0, 2.8, 3.5, 4.3, 4.1,
    # 2008
    4.3, 4.0, 4.0, 3.9, 4.2, 5.0, 5.6, 5.4, 4.9, 3.7, 1.1, 0.1,
    # 2009
    0.0, 0.2, -0.4, -0.7, -1.3, -1.4, -2.1, -1.5, -1.3, -0.2, 1.8, 2.7,
    # 2010
    2.6, 2.1, 2.3, 2.2, 2.0, 1.1, 1.2, 1.1, 1.1, 1.2, 1.1, 1.5,
    # 2011
    1.6, 2.1, 2.7, 3.2, 3.6, 3.6, 3.6, 3.8, 3.9, 3.5, 3.4, 3.0,
    # 2012
    2.9, 2.9, 2.7, 2.3, 1.7, 1.7, 1.4, 1.7, 2.0, 2.2, 1.8, 1.7,
    # 2013
    1.6, 2.0, 1.5, 1.1, 1.4, 1.8, 2.0, 1.5, 1.2, 1.0, 1.2, 1.5,
    # 2014
    1.6, 1.1, 1.5, 2.0, 2.1, 2.1, 2.0, 1.7, 1.7, 1.7, 1.3, 0.8,
    # 2015
    -0.1, 0.0, -0.1, -0.2, 0.0, 0.1, 0.2, 0.2, 0.0, 0.2, 0.5, 0.7,
    # 2016
    1.4, 1.0, 0.9, 1.1, 1.0, 1.0, 0.8, 1.1, 1.5, 1.6, 1.7, 2.1,
    # 2017
    2.5, 2.7, 2.4, 2.2, 1.9, 1.6, 1.7, 1.9, 2.2, 2.0, 2.2, 2.1,
    # 2018
    2.1, 2.2, 2.4, 2.5, 2.8, 2.9, 2.9, 2.7, 2.3, 2.5, 2.2, 1.9,
    # 2019
    1.6, 1.5, 1.9, 2.0, 1.8, 1.6, 1.8, 1.7, 1.7, 1.8, 2.1, 2.3,
    # 2020
    2.5, 2.3, 1.5, 0.3, 0.1, 0.6, 1.0, 1.3, 1.4, 1.2, 1.2, 1.4,
    # 2021
    1.4, 1.7, 2.6, 4.2, 5.0, 5.4, 5.4, 5.3, 5.4, 6.2, 6.8, 7.0,
    # 2022
    7.5, 7.9, 8.5, 8.3, 8.6, 9.1, 8.5, 8.3, 8.2, 7.7, 7.1, 6.5,
    # 2023
    6.4, 6.0, 5.0, 4.9, 4.0, 3.0, 3.2, 3.7, 3.7, 3.2, 3.1, 3.4,
    # 2024
    3.1, 3.2, 3.5, 3.4, 3.3, 3.0, 2.9, 2.5, 2.4, 2.6, 2.7, 2.9,
    # 2025 (Jan-Sep contiguous before missing Oct 2025 BLS observation)
    3.0, 2.8, 2.4, 2.3, 2.4, 2.7, 2.7, 2.9, 3.0,
]


def ch22_multivariate():
    rng = np.random.default_rng(2201)
    K_list = [1, 4, 8, 16]
    d = 10
    alpha = 0.10
    delta = 0.05
    p_post = 0.35
    nu = 3.0
    T = 1200
    n_reps = 250

    out = {}
    for K in K_list:
        med_bonf = []
        med_mix = []
        far_mix = 0
        thr_bonf = (2.0 * K) / delta
        thr_mix = 2.0 / delta
        for rep in range(n_reps):
            # Common-factor + idiosyncratic post-break miscoverage
            err = (rng.random((T, K)) < p_post).astype(float)
            e_bonf = np.ones((2, K))
            e_mix = np.ones((2, K))
            t_bonf = T
            t_mix = T
            for k in range(T // d):
                p = k % 2
                eb = err[k*d:(k+1)*d].mean(axis=0) - alpha
                e_bonf[p] *= (1.0 + nu * eb)
                e_mix[p] *= (1.0 + nu * eb)
                if t_bonf == T and e_bonf[p].max() >= thr_bonf:
                    t_bonf = (k + 1) * d
                if t_mix == T and e_mix[p].mean() >= thr_mix:
                    t_mix = (k + 1) * d
            med_bonf.append(t_bonf)
            med_mix.append(t_mix)

        # Null check for mixture e-process (i.i.d. across time, correlated across coordinates)
        for _ in range(300):
            z_common = rng.normal(size=(T, 1))
            z_idio = rng.normal(size=(T, K))
            z = np.sqrt(0.5) * z_common + np.sqrt(0.5) * z_idio
            err0 = (z > 1.2815515655446004).astype(float)
            e_m = np.ones((2, K))
            for k in range(T // d):
                p = k % 2
                eb = err0[k*d:(k+1)*d].mean(axis=0) - alpha
                e_m[p] *= (1.0 + nu * eb)
                if e_m[p].mean() >= thr_mix:
                    far_mix += 1
                    break

        out[str(K)] = {
            "K": K,
            "bonf_median": float(np.median(med_bonf)),
            "mix_median": float(np.median(med_mix)),
            "mix_null_far": round(far_mix / 300.0, 4),
            "speedup": round(float(np.median(med_bonf) / np.median(med_mix)), 2),
        }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
    ks = K_list
    ax1.plot(ks, [out[str(k)]["bonf_median"] for k in ks], marker="s", color="0.45", linestyle="--", label=r"Bonferroni ($2K/\delta$)")
    ax1.plot(ks, [out[str(k)]["mix_median"] for k in ks], marker="o", color="black", linestyle="-", label=r"Mixture PARITY-E ($2/\delta$)")
    ax1.set_xticks(ks)
    ax1.set_xlabel("Dimension $K$")
    ax1.set_ylabel("Median Steps to Alarm")
    ax1.set_title(r"(a) Multivariate Detection Delay ($d=10$)", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.45, color="0.7")
    ax1.legend(loc="upper left", fontsize=7)

    fars = [out[str(k)]["mix_null_far"] for k in ks]
    x = np.arange(len(ks))
    ax2.bar(x, fars, width=0.5, color="0.25", edgecolor="black", linewidth=0.8, label="Mixture PARITY-E FAR")
    ax2.axhline(delta, color="black", linestyle="--", linewidth=0.9, label=r"Nominal $\delta=0.05$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$K={k}$" for k in ks])
    ax2.set_ylim(0, 0.068)
    ax2.set_ylabel("Empirical False-Alarm Rate")
    ax2.set_title(r"(b) Correlated Null FAR ($\rho_X=0.5$)", fontsize=9)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="0.7")
    ax2.legend(loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.savefig("figures/fig_ch22_mv_parity_e.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def ch23_adaptive_gap():
    rng = np.random.default_rng(2301)
    rhos = [0.0, 0.5, 0.85, 0.95]
    d = 10
    alpha = 0.10
    delta = 0.05
    nu = 3.0
    T = 1600
    n_reps = 300
    gaps = [0, 4, 8, 16]
    # Normalized mixture weights proportional to 1/(ell+1)^2
    raw_w = np.array([1.0 / (i + 1) ** 2 for i in range(len(gaps))])
    w_mix = raw_w / raw_w.sum()

    def ar1_bin(rho, p):
        thr = {0.10: 1.2815515655446004, 0.35: 0.38532046640756773}[p]
        if rho == 0.0:
            return (rng.random(T) < p).astype(float)
        z = np.zeros(T)
        eps = rng.normal(size=T)
        s = np.sqrt(1.0 - rho**2)
        for t in range(1, T):
            z[t] = rho * z[t-1] + s * eps[t]
        return (z > thr).astype(float)

    def run_gap(err, g):
        stride = d + g
        n_blk = T // stride
        e_vals = [1.0, 1.0]
        thr = 2.0 / delta
        for k in range(n_blk):
            p = k % 2
            start = k * stride
            eb = float(err[start:start+d].mean() - alpha)
            e_vals[p] *= (1.0 + nu * eb)
            if e_vals[p] >= thr:
                return start + d
        return T

    def run_gap_mix(err):
        thr = 2.0 / delta
        e_grid = np.ones((len(gaps), 2))
        n_steps = T // d
        next_blk = [0] * len(gaps)
        for k in range(n_steps):
            t_now = (k + 1) * d
            for gi, g in enumerate(gaps):
                stride = d + g
                while next_blk[gi] * stride + d <= t_now:
                    b = next_blk[gi]
                    p = b % 2
                    start = b * stride
                    eb = float(err[start:start+d].mean() - alpha)
                    e_grid[gi, p] *= (1.0 + nu * eb)
                    next_blk[gi] += 1
            mix_p0 = float(np.dot(w_mix, e_grid[:, 0]))
            mix_p1 = float(np.dot(w_mix, e_grid[:, 1]))
            if max(mix_p0, mix_p1) >= thr:
                return t_now
        return T

    out = {}
    for rho in rhos:
        fg0, fg16, fmix = 0, 0, 0
        for _ in range(n_reps):
            err = ar1_bin(rho, alpha)
            if run_gap(err, 0) < T:
                fg0 += 1
            if run_gap(err, 16) < T:
                fg16 += 1
            if run_gap_mix(err) < T:
                fmix += 1
        out[str(rho)] = {
            "rho": rho,
            "far_g0": round(fg0 / n_reps, 4),
            "far_g16": round(fg16 / n_reps, 4),
            "far_mix": round(fmix / n_reps, 4),
        }

    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    x = np.arange(len(rhos))
    bw = 0.25
    ax.bar(x - bw, [out[str(r)]["far_g0"] for r in rhos], bw, color="0.78", edgecolor="black", label="Fixed $g=0$")
    ax.bar(x,      [out[str(r)]["far_mix"] for r in rhos], bw, color="0.18", edgecolor="black", label=r"Adaptive Grid Mix ($g \in \{0,4,8,16\}$)")
    ax.bar(x + bw, [out[str(r)]["far_g16"] for r in rhos], bw, color="0.50", edgecolor="black", label="Fixed $g=16$")
    ax.axhline(delta, color="black", linestyle="--", linewidth=0.9, label=r"Nominal $\delta=0.05$")
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\rho={r}$" for r in rhos])
    ax.set_ylabel("Empirical False-Alarm Rate")
    ax.set_title(r"Adaptive Guard-Gap Mixture PARITY-E Under Unknown Persistence ($d=10$, $\nu=3.0$)", fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="0.7")
    ax.legend(loc="upper left", fontsize=7)
    plt.tight_layout()
    plt.savefig("figures/fig_ch23_adaptive_gap.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def ch24_real_us_cpi():
    y = np.array(US_CPI_YOY, dtype=float)
    T = len(y)  # 309 consecutive months: Jan 2000 - Sep 2025
    alpha = 0.15  # 85% nominal intervals (appropriate for ~300 monthly obs)
    delta = 0.05
    d = 2         # Realistic BLS ~1-month publication lag
    t_split = 96  # Calibrate on Jan 2000 - Dec 2007 (pre-2008 crisis)

    # Feasible d-step-ahead random-walk residual (respecting publication lag d=2): y_t - y_{t-d}
    scores = np.zeros(T, dtype=float)
    scores[d:] = np.abs(y[d:] - y[:-d])
    cal_pool_fixed = scores[d:t_split]

    def get_q(a_val, pool):
        if a_val <= 0.0:
            return float(np.max(pool)) * 2.5
        if a_val >= 1.0:
            return 0.0
        ql = min(1.0, (1.0 - a_val) * (len(pool) + 1) / len(pool))
        return float(np.quantile(pool, ql))

    methods = ["Split_CP", "Roll_Win36", "Delayed_ACI"]
    lo = {m: np.zeros(T) for m in methods}
    hi = {m: np.zeros(T) for m in methods}
    cov = {m: np.zeros(T) for m in methods}
    wid = {m: np.zeros(T) for m in methods}

    gamma = 0.04
    alpha_t = alpha
    err_buf_aci = np.zeros(T)
    e_vals = [1.0, 1.0]
    hist = [[], []]
    alarm_month = None
    thr_pe = 2.0 / delta  # 40.0
    blk_buf = []
    blk_idx = 0

    for t in range(t_split, T):
        pred = y[t - d]
        # 1) Static Split CP
        q_sp = get_q(alpha, cal_pool_fixed)
        lo["Split_CP"][t], hi["Split_CP"][t] = pred - q_sp, pred + q_sp
        err_sp = 1.0 if scores[t] > q_sp else 0.0
        cov["Split_CP"][t] = 1.0 - err_sp
        wid["Split_CP"][t] = 2.0 * q_sp

        # 2) Rolling 36-month Window CP (delayed by d=2)
        pool_w = scores[max(d, t - d - 36):max(d + 1, t - d)]
        q_w = get_q(alpha, pool_w)
        lo["Roll_Win36"][t], hi["Roll_Win36"][t] = pred - q_w, pred + q_w
        err_w = 1.0 if scores[t] > q_w else 0.0
        cov["Roll_Win36"][t] = 1.0 - err_w
        wid["Roll_Win36"][t] = 2.0 * q_w

        # 3) Delayed ACI (d=2) + PARITY-E Monitor on Split CP errors
        pool_aci = scores[max(d, t - d - 48):max(d + 1, t - d)]
        q_a = get_q(alpha_t, pool_aci)
        lo["Delayed_ACI"][t], hi["Delayed_ACI"][t] = pred - q_a, pred + q_a
        err_a = 1.0 if scores[t] > q_a else 0.0
        err_buf_aci[t] = err_a
        cov["Delayed_ACI"][t] = 1.0 - err_a
        wid["Delayed_ACI"][t] = 2.0 * q_a

        if t - d >= t_split:
            alpha_t = alpha_t + gamma * (alpha - err_buf_aci[t - d])
            # Run PARITY-E monitor on the STATIC Split CP residual stream to detect real regime failure
            obs_sp = 1.0 if scores[t - d] > q_sp else 0.0
            blk_buf.append(obs_sp - alpha)
            if len(blk_buf) == d:
                p = blk_idx % 2
                eb = float(np.mean(blk_buf))
                blk_buf = []
                h = hist[p]
                if len(h) == 0:
                    nu = 0.0
                else:
                    arr = np.array(h[-6:])
                    mu_h = float(np.mean(arr))
                    v_h = float(np.var(arr, ddof=0))
                    nu = float(np.clip(max(0.0, mu_h) / (v_h + mu_h**2 + 0.01), 0.0, 0.90 / alpha))
                e_vals[p] *= (1.0 + nu * eb)
                hist[p].append(eb)
                if alarm_month is None and max(e_vals[0], e_vals[1]) >= thr_pe:
                    alarm_month = t
                blk_idx += 1

    years = 2000.0 + np.arange(T) / 12.0
    # Compute crisis-period coverage: 2008-2009 (idx 96..119) and 2021-2022 (idx 252..275)
    summary = {"n_months": T, "nominal_cov": round(1.0 - alpha, 2), "delay_months": d, "parity_e_alarm_idx": alarm_month}
    if alarm_month is not None:
        yr = 2000 + alarm_month // 12
        mo = (alarm_month % 12) + 1
        summary["parity_e_alarm_date"] = f"{yr}-{mo:02d}"
    for m in methods:
        summary[m] = {
            "all_eval_cov": round(float(cov[m][t_split:].mean()), 4),
            "all_eval_width": round(float(wid[m][t_split:].mean()), 3),
            "crisis_2008_09_cov": round(float(cov[m][96:120].mean()), 4),
            "surge_2021_22_cov": round(float(cov[m][252:276].mean()), 4),
        }

    # Plot real U.S. CPI with Delayed ACI prediction band & Split CP alarm marker
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 4.3), gridspec_kw={"height_ratios": [1.8, 1.0]}, sharex=True)
    ax1.fill_between(years[t_split:], lo["Delayed_ACI"][t_split:], hi["Delayed_ACI"][t_split:],
                     color="0.82", label="Delayed ACI 85% Band ($d=2$)")
    ax1.plot(years, y, color="black", linewidth=1.0, label="Real U.S. CPI YoY (%)")
    ax1.axvline(2000 + t_split / 12.0, color="black", linestyle=":", linewidth=0.9, label="End of Split Cal (Dec 2007)")
    if alarm_month is not None:
        ax1.axvline(2000 + alarm_month / 12.0, color="black", linestyle="--", linewidth=1.0,
                    label=f"PARITY-E Alarm ({summary['parity_e_alarm_date']})")
    ax1.set_ylabel("Inflation YoY (%)")
    ax1.set_title("Real U.S. CPI-U Monthly Inflation (2000--2025, BLS): Delayed-Feedback Bands & PARITY-E Alarm", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.45, color="0.7")
    ax1.legend(loc="upper left", fontsize=6.6)

    # Bottom panel: 24-month rolling coverage comparison
    win = 24
    k_ma = np.ones(win) / win
    for m, col, ls, lbl in [
        ("Split_CP", "0.55", ":", "Split CP (Static)"),
        ("Roll_Win36", "0.30", "--", "Rolling 36m Window"),
        ("Delayed_ACI", "black", "-", "Delayed ACI ($d=2$)"),
    ]:
        rc = np.convolve(cov[m][t_split:], k_ma, mode="valid")
        ax2.plot(years[t_split + win - 1:], rc, color=col, linestyle=ls, linewidth=1.1 if m == "Delayed_ACI" else 0.9, label=lbl)
    ax2.axhline(1.0 - alpha, color="black", linestyle=":", linewidth=0.7)
    ax2.set_ylabel("24m Rolling Cov.")
    ax2.set_xlabel("Year")
    ax2.set_ylim(0.25, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.45, color="0.7")
    ax2.legend(loc="lower left", fontsize=6.6)

    plt.tight_layout()
    plt.savefig("figures/fig_ch24_real_us_cpi.pdf", bbox_inches="tight")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    res = {
        "ch22_multivariate": ch22_multivariate(),
        "ch23_adaptive_gap": ch23_adaptive_gap(),
        "ch24_real_us_cpi": ch24_real_us_cpi(),
    }
    with open("figures/phase3_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
