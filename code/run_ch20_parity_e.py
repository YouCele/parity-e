"""Numerical verification of Chapter 20:
PARITY-E (Parity-Alternating Risk-Invariance Testing & E-Process-Gated Control)
Tests adaptive variance-scaled predictable (aGRAPA-style) betting on parity blocks
against fixed nu=0.65 and fixed nu=5.0 across rho in {0.0, 0.6, 0.9}.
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
    if rho == 0.0:
        return (rng.random(T) < p).astype(float)
    z = np.zeros(T)
    eps = rng.normal(size=T)
    s = np.sqrt(1.0 - rho**2)
    for t in range(1, T):
        z[t] = rho * z[t-1] + s * eps[t]
    return (z > thresh).astype(float)


def run_parity_e_chain(err, d, alpha=0.10, delta=0.05, c_cap=0.90, eps0=0.005):
    """Adaptive variance-scaled two-chain delayed block e-process (PARITY-E).
    Each parity chain maintains strictly past observations to pick nu_m in [0, c_cap/alpha].
    """
    thr = 2.0 / delta
    e_vals = [1.0, 1.0]
    hist = [[], []]
    n_blocks = len(err) // d
    nu_max = c_cap / alpha  # 9.0 at alpha=0.10, c_cap=0.90

    for k in range(n_blocks):
        p = k % 2
        e_bar = float(np.mean(err[k*d:(k+1)*d]) - alpha)
        h = hist[p]
        if len(h) == 0:
            nu = 0.0  # warm-up step: zero stake on first unseen block
        else:
            arr = np.array(h)
            mu_hat = float(np.mean(arr))
            var_hat = float(np.var(arr, ddof=0))
            # Predictable second-moment variance-scaled (aGRAPA-style) stake clipped strictly to [0, c_cap/alpha]
            raw = max(0.0, mu_hat) / (var_hat + mu_hat**2 + eps0)
            nu = float(np.clip(raw, 0.0, nu_max))
        e_vals[p] *= (1.0 + nu * e_bar)
        hist[p].append(e_bar)
        if e_vals[p] >= thr:
            return (k + 1) * d
    return len(err)


def run_fixed_block(err, d, nu, alpha=0.10, delta=0.05):
    thr = 2.0 / delta
    e_vals = [1.0, 1.0]
    n_blocks = len(err) // d
    for k in range(n_blocks):
        p = k % 2
        e_bar = float(np.mean(err[k*d:(k+1)*d]) - alpha)
        e_vals[p] *= (1.0 + nu * e_bar)
        if e_vals[p] >= thr:
            return (k + 1) * d
    return len(err)


def main():
    rng = np.random.default_rng(202612)
    alpha = 0.10
    delta = 0.05
    d = 10
    T = 1600
    n_null = 500
    n_det = 300
    rhos = [0.0, 0.6, 0.9]

    null_summary = {}
    det_summary = {}

    for rho in rhos:
        f_065, f_50, f_pe = 0, 0, 0
        for _ in range(n_null):
            err = ar1_binary(rng, T, rho, alpha)
            if run_fixed_block(err, d, 0.65, alpha, delta) < T:
                f_065 += 1
            if run_fixed_block(err, d, 5.0, alpha, delta) < T:
                f_50 += 1
            if run_parity_e_chain(err, d, alpha, delta) < T:
                f_pe += 1
        null_summary[str(rho)] = {
            "fixed_065_far": round(f_065 / n_null, 4),
            "fixed_50_far": round(f_50 / n_null, 4),
            "parity_e_far": round(f_pe / n_null, 4),
        }

        d_065, d_50, d_pe = [], [], []
        for _ in range(n_det):
            err = ar1_binary(rng, T, rho, 0.35)
            d_065.append(run_fixed_block(err, d, 0.65, alpha, delta))
            d_50.append(run_fixed_block(err, d, 5.0, alpha, delta))
            d_pe.append(run_parity_e_chain(err, d, alpha, delta))
        det_summary[str(rho)] = {
            "fixed_065_med": float(np.median(d_065)),
            "fixed_50_med": float(np.median(d_50)),
            "parity_e_med": float(np.median(d_pe)),
        }

    out = {"d": d, "alpha": alpha, "delta": delta, "null": null_summary, "detection": det_summary}
    with open("figures/ch20_parity_e_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    # Plot 2-panel monochrome figure
    x = np.arange(len(rhos))
    w = 0.26
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # Panel (a): Null FAR across correlation regimes
    ax1.bar(x - w, [null_summary[str(r)]["fixed_065_far"] for r in rhos], w, color="0.78", edgecolor="black", linewidth=0.7, label=r"Fixed $\nu=0.65$")
    ax1.bar(x,     [null_summary[str(r)]["fixed_50_far"] for r in rhos], w, color="0.45", edgecolor="black", linewidth=0.7, label=r"Fixed $\nu=5.0$")
    ax1.bar(x + w, [null_summary[str(r)]["parity_e_far"] for r in rhos], w, color="0.15", edgecolor="black", linewidth=0.7, label="PARITY-E (adaptive)")
    ax1.axhline(delta, color="black", linestyle="--", linewidth=0.9, label=r"Nominal $\delta=0.05$")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$\\rho={r}$" for r in rhos])
    ax1.set_ylim(0, 0.068)
    ax1.set_ylabel("Empirical False-Alarm Rate")
    ax1.set_title(r"(a) Null FAR Across Correlation ($d=10$)", fontsize=9)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, color="0.7")
    ax1.legend(loc="upper left", fontsize=6.5)

    # Panel (b): Median post-break detection delay
    ax2.bar(x - w, [det_summary[str(r)]["fixed_065_med"] for r in rhos], w, color="0.78", edgecolor="black", linewidth=0.7, label=r"Fixed $\nu=0.65$")
    ax2.bar(x,     [det_summary[str(r)]["fixed_50_med"] for r in rhos], w, color="0.45", edgecolor="black", linewidth=0.7, label=r"Fixed $\nu=5.0$")
    ax2.bar(x + w, [det_summary[str(r)]["parity_e_med"] for r in rhos], w, color="0.15", edgecolor="black", linewidth=0.7, label="PARITY-E (adaptive)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"$\\rho={r}$" for r in rhos])
    ax2.set_ylabel("Median Steps to Alarm")
    ax2.set_title(r"(b) Detection Delay ($0.10 \to 0.35$, $d=10$)", fontsize=9)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, color="0.7")
    ax2.legend(loc="upper left", fontsize=6.5)

    plt.tight_layout()
    plt.savefig("figures/fig_parity_e.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
