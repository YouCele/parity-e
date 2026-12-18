"""Numerical verification of Chapter 19:
2-Chain Delayed Block-E-Process vs. d-Track E-Process (Chapter 18)
under the exact non-negativity betting domain nu in [0, 1/alpha].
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

def ar1_binary(rng, T, rho, p):
    thresh = {0.10: 1.2815515655446004, 0.35: 0.38532046640756773}[p]
    z = np.zeros(T)
    eps = rng.normal(size=T)
    s = np.sqrt(1.0 - rho**2)
    for t in range(1, T):
        z[t] = rho * z[t-1] + s * eps[t]
    return (z > thresh).astype(float)


def eval_null(n_reps=500, T=1200, alpha=0.10, delta=0.05, rho=0.6, nu=5.0, delays=(5, 10, 20, 40), seed=99):
    rng = np.random.default_rng(seed)
    res = {}
    for d in delays:
        far_dtrack = 0
        far_block = 0
        for _ in range(n_reps):
            err = ar1_binary(rng, T, rho, alpha)
            # 1) d-track monitor (exact nu in [0, 1/alpha])
            tracks = np.ones(d)
            thr_dt = d / delta
            for t in range(d, T):
                r = t % d
                tracks[r] *= (1.0 + nu * (err[t] - alpha))
                if tracks[r] >= thr_dt:
                    far_dtrack += 1
                    break

            # 2) 2-chain delayed block-e-process (exact nu in [0, 1/alpha])
            e_even = 1.0
            e_odd = 1.0
            thr_blk = 2.0 / delta
            for k in range(T // d):
                nu_k = 0.0 if k == 0 else nu
                e_bar = float(np.mean(err[k*d:(k+1)*d]) - alpha)
                if k % 2 == 0:
                    e_even *= (1.0 + nu_k * e_bar)
                else:
                    e_odd *= (1.0 + nu * e_bar)
                if e_even >= thr_blk or e_odd >= thr_blk:
                    far_block += 1
                    break

        res[str(d)] = {
            "delay": d,
            "far_dtrack": round(far_dtrack / n_reps, 4),
            "far_block": round(far_block / n_reps, 4),
        }
    return res


def eval_detection_delay(n_reps=300, T=1600, alpha=0.10, delta=0.05, p_post=0.35, delays=(5, 10, 20, 40), seed=314):
    rng = np.random.default_rng(seed)
    res = {}
    for d in delays:
        dt_065, dt_50, blk_50 = [], [], []
        thr_dt, thr_blk = d / delta, 2.0 / delta
        for _ in range(n_reps):
            err = (rng.random(T) < p_post).astype(float)
            # d-track with old conservative nu=0.65
            tr = np.ones(d)
            t_hit = T
            for t in range(d, T):
                r = t % d
                tr[r] *= (1.0 + 0.65 * (err[t] - alpha))
                if tr[r] >= thr_dt:
                    t_hit = t
                    break
            dt_065.append(t_hit)

            # d-track with sharp nu=5.0
            tr = np.ones(d)
            t_hit = T
            for t in range(d, T):
                r = t % d
                tr[r] *= (1.0 + 5.0 * (err[t] - alpha))
                if tr[r] >= thr_dt:
                    t_hit = t
                    break
            dt_50.append(t_hit)

            # 2-chain block with equal nu=5.0
            e_even, e_odd = 1.0, 1.0
            t_hit = T
            for k in range(T // d):
                nu_k = 0.0 if k == 0 else 5.0
                e_bar = float(np.mean(err[k*d:(k+1)*d]) - alpha)
                if k % 2 == 0:
                    e_even *= (1.0 + nu_k * e_bar)
                else:
                    e_odd *= (1.0 + 5.0 * e_bar)
                if e_even >= thr_blk or e_odd >= thr_blk:
                    t_hit = (k + 1) * d
                    break
            blk_50.append(t_hit)

        res[str(d)] = {
            "delay": d,
            "dtrack_nu065_med": float(np.median(dt_065)),
            "dtrack_nu50_med": float(np.median(dt_50)),
            "block_nu50_med": float(np.median(blk_50)),
        }
    return res


def main():
    null_res = eval_null()
    det_res = eval_detection_delay()
    out = {"null_nu5": null_res, "detection": det_res}
    with open("figures/ch19_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    delays = [5, 10, 20, 40]
    x = np.arange(len(delays))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Null FAR under equal nu=5.0
    f_dt = [null_res[str(d)]["far_dtrack"] for d in delays]
    f_bk = [null_res[str(d)]["far_block"] for d in delays]
    ax1.bar(x - w/2, f_dt, width=w, color="0.65", edgecolor="black", linewidth=0.8, label=r"$d$-Track ($\nu=5$)")
    ax1.bar(x + w/2, f_bk, width=w, color="0.20", edgecolor="black", linewidth=0.8, label=r"2-Chain Block ($\nu=5$)")
    ax1.axhline(0.05, color="black", linestyle="--", linewidth=0.9, label=r"Nominal $\delta=0.05$")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$d={d}$" for d in delays])
    ax1.set_ylim(0, 0.068)
    ax1.set_ylabel("Empirical False-Alarm Rate")
    ax1.set_title(r"(a) Null FAR under AR(1) $\rho=0.6$", fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="0.7")
    ax1.legend(loc="upper right", fontsize=6.6)

    # Panel (b): Fair equal-nu detection delay + betting-domain gain
    m_old = [det_res[str(d)]["dtrack_nu065_med"] for d in delays]
    m_dt = [det_res[str(d)]["dtrack_nu50_med"] for d in delays]
    m_bk = [det_res[str(d)]["block_nu50_med"] for d in delays]
    ax2.plot(delays, m_old, marker="^", color="0.55", linestyle=":", linewidth=1.0, markersize=4.5, label=r"$d$-Track ($\nu=0.65$)")
    ax2.plot(delays, m_bk, marker="o", color="0.25", linestyle="--", linewidth=1.1, markersize=4.2, label=r"2-Chain Block ($\nu=5$)")
    ax2.plot(delays, m_dt, marker="s", color="black", linestyle="-", linewidth=1.25, markersize=4.2, label=r"$d$-Track ($\nu=5$)")
    ax2.set_xticks(delays)
    ax2.set_xlabel("Feedback delay $d$")
    ax2.set_ylabel("Median Steps to Alarm")
    ax2.set_title(r"(b) Detection Delay ($0.10 \to 0.35$)", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.45, color="0.7")
    ax2.legend(loc="upper left", fontsize=6.6)

    plt.tight_layout()
    plt.savefig("figures/fig_block_eprocess.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
