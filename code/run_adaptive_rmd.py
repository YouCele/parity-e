"""Adaptive two-chain PARITY-E RMD (strictly same-chain past blocks, eps0 = alpha(1-alpha)/d)."""
import numpy as np
from run_restart_comparison import generate_errors_batch, rmst

def sim_adaptive_2ch(err, d, alpha=0.10, delta=0.05, c_cap=0.90, window=15):
    reps, T = err.shape
    nb = T // d
    eblk = (err[:, :nb * d] - alpha).reshape(reps, nb, d)
    ebar = np.mean(eblk, axis=2)
    eps0 = alpha * (1.0 - alpha) / d
    thr = 2.0 / delta
    stop = np.full(reps, np.inf)
    for p in (0, 1):
        ep = ebar[:, p::2]
        A = np.zeros(reps)
        for j in range(ep.shape[1]):
            mm = j + 1
            cm = 1.0 / (mm * (mm + 1.0))
            if (p == 0 and j == 0) or j < 3:
                nu = np.zeros(reps)
            else:
                lo = max(0, j - window)
                h = ep[:, lo:j]
                mu = np.mean(h, axis=1)
                ex2 = np.mean(h * h, axis=1)
                nu = np.where(mu > 0.0, mu / (ex2 + eps0), 0.0)
                nu = np.clip(nu, 0.0, c_cap / alpha)
            A = (A + cm) * (1.0 + nu * ep[:, j])
            M = A + 1.0 / (mm + 1.0)
            t_rev = (p + 2 * j + 1) * d - 1 + d
            hit = (M >= thr) & (t_rev < stop)
            stop[hit] = t_rev
    return stop

if __name__ == "__main__":
    rng = np.random.default_rng(999)
    alpha, delta = 0.10, 0.05
    rows = [
        ("iid", 10, 0.02, 16000), ("iid", 10, 0.05, 6000),
        ("iid", 40, 0.02, 16000), ("iid", 40, 0.03, 12000),
        ("iid", 40, 0.05, 6000),  ("iid", 40, 0.25, 1500),
        ("ma_weak", 40, 0.03, 12000), ("ma_weak", 40, 0.05, 6000),
        ("ma_corr", 40, 0.05, 6000),  ("ma_corr", 40, 0.25, 1500),
    ]
    for mode, d, sh, Tp in rows:
        bt = 50 * d
        err = generate_errors_batch(200, bt + Tp, d, alpha, shift=sh, break_t=bt, mode=mode, rng=rng)
        sa = sim_adaptive_2ch(err, d, alpha=alpha, delta=delta)
        r_ad, p_ad = rmst(sa, bt + d, Tp)
        print(f"{mode:<8} d={d:2d} sh={sh:.2f}: adp RMD = {r_ad:7.0f} ({p_ad:3.0f}%)")
