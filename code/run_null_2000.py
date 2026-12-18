"""
Strict H0^(d) null calibration benchmark (2,000 replications + 95% Wilson CIs).
NO AR(1) nulls (since AR(1) leaks beyond lag d).
Null processes that strictly satisfy E[err_t | F_{t-d}] <= alpha for all t >= d:
  1. iid        : independent Bernoulli(alpha)
  2. ma_corr    : equal-weight Gaussian MA(d-1) thresholded at alpha (zero lag >= d)
  3. block_dup  : one Bernoulli(alpha) draw per block of length d, copied across block
                  (the exact worst-case adversary from Theorem 2)

Evaluates the fresh-capital restart detectors (nu_0 = 0, delta = 0.05, alpha = 0.10)
with BOTH fixed stakes (nu = 5.0 for 2-chain, nu = 2.0 for d-track) and adaptive stakes.
"""
import numpy as np
from scipy.stats import norm
import time


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def gen_null_batch(reps, T, d, alpha, mode, rng):
    if mode == "iid":
        return (rng.random((reps, T)) < alpha).astype(np.float64)
    elif mode == "ma_corr":
        thr = norm.ppf(1.0 - alpha)
        eps = rng.standard_normal((reps, T + d - 1))
        cs = np.concatenate([np.zeros((reps, 1)), np.cumsum(eps, axis=1)], axis=1)
        z = (cs[:, d:d + T] - cs[:, :T]) / np.sqrt(d)
        return (z > thr).astype(np.float64)
    elif mode == "block_dup":
        nb = T // d
        u = (rng.random((reps, nb)) < alpha).astype(np.float64)
        return np.repeat(u, d, axis=1)[:, :T]
    else:
        raise ValueError(mode)


def test_null_restart(err, d, alpha=0.10, delta=0.05, nu_fixed=5.0):
    reps, T = err.shape
    nb = T // d
    e = err[:, :nb * d] - alpha
    eblk = e.reshape(reps, nb, d)
    ebar = np.mean(eblk, axis=2)

    thr_2 = 2.0 / delta
    thr_d = d / delta
    thr_avg = 1.0 / delta

    # 1. Two-chain parity block (fixed nu = 5.0, nu_0 = 0)
    fa_2_fix = np.zeros(reps, dtype=bool)
    for p in (0, 1):
        ep = ebar[:, p::2]
        A = np.zeros(reps)
        for j in range(ep.shape[1]):
            mm = j + 1
            cm = 1.0 / (mm * (mm + 1.0))
            nu = 0.0 if (p == 0 and j == 0) else nu_fixed
            A = (A + cm) * (1.0 + nu * ep[:, j])
            M = A + 1.0 / (mm + 1.0)
            fa_2_fix |= (M >= thr_2)

    # 2. Two-chain parity block (adaptive stake with eps_0 scaled as alpha(1-alpha)/d)
    eps0 = alpha * (1.0 - alpha) / d
    fa_2_ad = np.zeros(reps, dtype=bool)
    for p in (0, 1):
        ep = ebar[:, p::2]
        A = np.zeros(reps)
        for j in range(ep.shape[1]):
            mm = j + 1
            cm = 1.0 / (mm * (mm + 1.0))
            if (p == 0 and j == 0) or j < 3:
                nu = 0.0
            else:
                lo = max(0, j - 15)
                h = ep[:, lo:j]
                mu = np.mean(h, axis=1)
                ex2 = np.mean(h * h, axis=1)
                nu = np.where(mu > 0.0, mu / (ex2 + eps0), 0.0)
                nu = np.clip(nu, 0.0, 0.90 / alpha)
            A = (A + cm) * (1.0 + nu * ep[:, j])
            M = A + 1.0 / (mm + 1.0)
            fa_2_ad |= (M >= thr_2)

    # 3. d-track (fixed nu = 5.0, nu_0 = 0) & fixed-time avg(1/delta)
    A_r = np.zeros((reps, d))
    fa_d = np.zeros(reps, dtype=bool)
    fa_avg = np.zeros(reps, dtype=bool)
    for b in range(nb):
        mm = b + 1
        cm = 1.0 / (mm * (mm + 1.0))
        nu = 0.0 if b == 0 else nu_fixed
        A_r = (A_r + cm) * (1.0 + nu * eblk[:, b, :])
        M_r = A_r + 1.0 / (mm + 1.0)
        fa_d |= np.any(M_r >= thr_d, axis=1)
        fa_avg |= (np.mean(M_r, axis=1) >= thr_avg)

    return fa_2_fix, fa_2_ad, fa_d, fa_avg


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    reps = 2000
    alpha, delta = 0.10, 0.05
    print(f"Strict H0^(d) null calibration ({reps} reps, alpha={alpha}, delta={delta}, nu_fix=5.0)")
    print(f"{'mode':<10} {'d':>3} {'T':>5} | {'2-ch(fix) [95% CI]':<22} {'2-ch(adp) [95% CI]':<22} {'d-trk(fix) [95% CI]':<22} {'avg1/d* [95% CI]':<22}")
    for mode in ["iid", "ma_corr", "block_dup"]:
        for d in [10, 40]:
            T = 4000 if d == 10 else 8000
            err = gen_null_batch(reps, T, d, alpha, mode, rng)
            f2f, f2a, fd, fa = test_null_restart(err, d, alpha=alpha, delta=delta, nu_fixed=5.0)
            def fmt(arr):
                p, lo, hi = wilson_ci(int(np.sum(arr)), reps)
                return f"{p:.4f} [{lo:.3f},{hi:.3f}]"
            print(f"{mode:<10} {d:>3d} {T:>5d} | {fmt(f2f):<22} {fmt(f2a):<22} {fmt(fd):<22} {fmt(fa):<22}")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
