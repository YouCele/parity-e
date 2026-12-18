"""
Reproducible comparison of delayed conformal shift monitors with the exact same
fresh-capital restart mixture (e-detector):
  A_m = (A_{m-1} + 1/(m(m+1))) * (1 + nu_m * e_m)
  M_m = A_m + 1/(m+1)

Monitors:
  1. Two-chain parity block (2/delta)     : anytime-valid under H0^(d)
  2. d-track union bound (d/delta)        : anytime-valid under H0^(d)
  3. Averaged tracks (1/delta fixed-time) : valid fixed-time e-value (Vovk & Wang 2021);
                                            used here as an aggressive lower bar for stopping

Reports:
  - Empirical null FAR under exact H0^(d) (iid, ma_weak, ma_corr)
  - Oracle optimal stake growth rates g_2/(2d), g_t/d, and ratio
  - Both conditional median (detection %) AND unconditional restricted mean delay
    (censored at T_post so non-detections contribute T_post, avoiding survivorship bias).
"""

import numpy as np
from scipy.stats import norm
import time


def generate_errors_batch(reps, T, d, alpha, shift=0.0, break_t=None, mode="ma_corr", rng=None):
    if rng is None:
        rng = np.random.default_rng()
    p = np.full(T, alpha, dtype=float)
    if break_t is not None and break_t < T:
        p[break_t:] = np.minimum(0.99, alpha + shift)
    if mode == "iid":
        return (rng.random((reps, T)) < p[None, :]).astype(np.float64)

    thr = norm.ppf(1.0 - p)
    if mode == "ma_weak":
        L = d - 1
        eps = rng.standard_normal((reps, T + L))
        if L > 0:
            cs = np.concatenate([np.zeros((reps, 1)), np.cumsum(eps, axis=1)], axis=1)
            prev_sum = cs[:, L:L + T] - cs[:, :T]
            w = 0.25 / np.sqrt(L)
            sd = np.sqrt(1.0 + L * w * w)
            z = (eps[:, L:L + T] + w * prev_sum) / sd
        else:
            z = eps[:, :T]
        return (z > thr[None, :]).astype(np.float64)
    elif mode == "ma_corr":
        eps = rng.standard_normal((reps, T + d - 1))
        cs = np.concatenate([np.zeros((reps, 1)), np.cumsum(eps, axis=1)], axis=1)
        z = (cs[:, d:d + T] - cs[:, :T]) / np.sqrt(d)
        return (z > thr[None, :]).astype(np.float64)
    else:
        raise ValueError(mode)


def oracle_stake(err_samples, alpha=0.10, c_cap=0.90):
    e = err_samples - alpha
    grid = np.linspace(0.0, c_cap / alpha, 401)
    vals = np.mean(np.log(1.0 + np.outer(grid, e)), axis=1)
    idx = int(np.argmax(vals))
    return float(grid[idx]), float(vals[idx])


def simulate_oracle(err, d, nu_2ch, nu_trk, alpha=0.10, delta=0.05):
    reps, T = err.shape
    n_blocks = T // d
    e = err[:, :n_blocks * d] - alpha
    e_blk = e.reshape(reps, n_blocks, d)
    e_bar = np.mean(e_blk, axis=2)

    thr_2ch = 2.0 / delta
    thr_dtr = d / delta
    thr_avg1 = 1.0 / delta

    # 1. Two-chain parity block (nu_0 = 0 on block 0)
    stop_2 = np.full(reps, np.inf)
    for p in (0, 1):
        ep = e_bar[:, p::2]
        A = np.zeros(reps)
        for j in range(ep.shape[1]):
            mm = j + 1
            c_m = 1.0 / (mm * (mm + 1.0))
            nu = 0.0 if (p == 0 and j == 0) else nu_2ch
            A = (A + c_m) * (1.0 + nu * ep[:, j])
            M = A + 1.0 / (mm + 1.0)
            t_rev = (p + 2 * j + 1) * d - 1 + d
            hit = (M >= thr_2ch) & (t_rev < stop_2)
            stop_2[hit] = t_rev

    # 2 & 3. Interleaved d tracks
    A_r = np.zeros((reps, d))
    stop_dtr = np.full(reps, np.inf)
    stop_avg1 = np.full(reps, np.inf)
    for b in range(n_blocks):
        mm = b + 1
        c_m = 1.0 / (mm * (mm + 1.0))
        nu = 0.0 if b == 0 else nu_trk
        A_r = (A_r + c_m) * (1.0 + nu * e_blk[:, b, :])
        M_r = A_r + 1.0 / (mm + 1.0)

        cross_d = M_r >= thr_dtr
        any_d = np.any(cross_d, axis=1) & np.isinf(stop_dtr)
        if np.any(any_d):
            stop_dtr[any_d] = b * d + np.argmax(cross_d[any_d], axis=1) + d

        mean_M = np.mean(M_r, axis=1)
        t_rev = (b + 1) * d - 1 + d
        stop_avg1[(mean_M >= thr_avg1) & np.isinf(stop_avg1)] = t_rev

    return stop_2, stop_dtr, stop_avg1


def rmst(stops, t0, T_post):
    """Restricted mean detection delay (non-detections censored at T_post)."""
    delays = np.where(np.isfinite(stops) & (stops >= t0), np.minimum(stops - t0, T_post), T_post)
    det_rate = 100.0 * float(np.mean(np.isfinite(stops) & (stops >= t0)))
    return float(np.mean(delays)), det_rate


def main():
    t0_wall = time.time()
    rng = np.random.default_rng(999)
    alpha, delta = 0.10, 0.05

    rng_null = np.random.default_rng(123)
    print("=== NULL FALSE ALARM RATE (Exact H0^(d), target <= 0.050, oracle stakes) ===")
    print(f"{'mode':<8} {'d':>3} {'T':>5} {'2-ch(2/d)':>10} {'d-trk(d/d)':>11} {'avg1(1/d)*':>11}")
    for mode in ["iid", "ma_weak", "ma_corr"]:
        for d in [10, 40]:
            T_n = 8000 if d == 40 else 4000
            # Separate rng_null keeps the oracle power loop below 100% reproducible on seed 999
            samp = generate_errors_batch(100, max(200 * d, 4000), d, alpha, shift=0.05, break_t=0, mode=mode, rng=rng_null)
            nb = samp.shape[1] // d
            nu2, _ = oracle_stake(np.mean(samp[:, :nb * d].reshape(100, nb, d), axis=2).ravel(), alpha)
            nut, _ = oracle_stake(samp[:, :nb * d].ravel(), alpha)
            err_n = generate_errors_batch(400, T_n, d, alpha, shift=0.0, break_t=None, mode=mode, rng=rng_null)
            s2n, sdn, san = simulate_oracle(err_n, d, nu2, nut, alpha=alpha, delta=delta)
            print(f"{mode:<8} {d:>3d} {T_n:>5d} {np.mean(np.isfinite(s2n)):>10.3f} "
                  f"{np.mean(np.isfinite(sdn)):>11.3f} {np.mean(np.isfinite(san)):>11.3f}")
    print("*avg1(1/d) is a fixed-time e-value, not guaranteed anytime-valid under sequential peeking.\n")

    print("=== ORACLE STAKE COMPARISON (fresh-capital restart, late break = 50*d) ===")
    print("Reports: g2/(2d), gt/d, ratio, and Restricted Mean Delay (det%) censored at T_post.")
    for mode in ["iid", "ma_weak", "ma_corr"]:
        for d in [10, 40]:
            print(f"\n--- mode = {mode}, d = {d} ---")
            print(f"{'sh':>4} {'nu2':>5} {'nut':>5} {'g2/2d':>8} {'gt/d':>8} {'rat':>5} | {'2-ch RMD(det%)':>15} {'d-trk RMD(det%)':>16} {'avg1/d RMD(det%)':>17}")
            for sh, Tp in [(0.02, 16000), (0.03, 12000), (0.05, 6000), (0.25, 1500)]:
                samp = generate_errors_batch(100, max(200 * d, 4000), d, alpha, shift=sh, break_t=0, mode=mode, rng=rng)
                nb = samp.shape[1] // d
                nu2, g2 = oracle_stake(np.mean(samp[:, :nb * d].reshape(100, nb, d), axis=2).ravel(), alpha)
                nut, gt = oracle_stake(samp[:, :nb * d].ravel(), alpha)
                rat = (g2 / (2.0 * d)) / max(gt / d, 1e-12)

                bt = 50 * d
                err = generate_errors_batch(200, bt + Tp, d, alpha, shift=sh, break_t=bt, mode=mode, rng=rng)
                s2, sd, sa1 = simulate_oracle(err, d, nu2, nut, alpha=alpha, delta=delta)
                t0 = bt + d
                r2, p2 = rmst(s2, t0, Tp)
                rd, pd = rmst(sd, t0, Tp)
                ra, pa = rmst(sa1, t0, Tp)
                print(f"{sh:>4.2f} {nu2:>5.2f} {nut:>5.2f} {g2/(2*d):>8.5f} {gt/d:>8.5f} {rat:>5.1f} | "
                      f"{r2:>7.0f} ({p2:3.0f}%)  {rd:>8.0f} ({pd:3.0f}%)  {ra:>9.0f} ({pa:3.0f}%)")

    print(f"\nDone in {time.time() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
