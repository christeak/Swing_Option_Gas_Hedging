"""
Swing option pricing by Least-Squares Monte Carlo (Longstaff-Schwartz).

Contract: daily exercise over N dates, base volume DCQ, at most n_swings days at
(1 +/- d) * DCQ, optional Take-or-Pay penalty on the total volume.
Model: arithmetic Ornstein-Uhlenbeck spot, exact simulation.

Functions are the ones used in notebooks/Swing_Option_LSMC.ipynb.
"""

import numpy as np


def ou_paths(S0, kappa, theta, sigma, dt, N, paths, seed=None):
    # Exact simulation of an arithmetic OU. Returns (paths, N+1), column 0 = S0.
    rng = np.random.default_rng(seed)
    phi = np.exp(-kappa * dt)
    sd = sigma * np.sqrt((1 - phi**2) / (2 * kappa))
    S = np.empty((paths, N + 1))
    S[:, 0] = S0
    for t in range(1, N + 1):
        S[:, t] = theta + (S[:, t-1] - theta) * phi + sd * rng.standard_normal(paths)
    return S


def theta_fwd(S0, kappa, r, T):
    # Constant theta such that E[S_T] = S0 * exp(rT).
    return S0 * (np.exp(r * T) - np.exp(-kappa * T)) / (1 - np.exp(-kappa * T))


def features(S_i, K, X_i=None):
    # Regression basis. X_i: optional extra state variables (e.g. weather), (paths, p).
    x = S_i / K - 1.0
    cols = [np.ones_like(x), x, x**2, x**3, np.maximum(x, 0)]
    if X_i is not None:
        X_i = np.atleast_2d(X_i.T).T
        for c in range(X_i.shape[1]):
            w = X_i[:, c]
            cols += [w, w**2, w * x]
    return np.column_stack(cols)


def build_states(n_swings):
    states = [(n, k) for n in range(n_swings + 1)
              for k in range(-(n_swings - n), n_swings - n + 1)]
    idx = {s: j for j, s in enumerate(states)}
    up = np.array([idx[(n-1, k+1)] if n > 0 else -1 for n, k in states])
    dn = np.array([idx[(n-1, k-1)] if n > 0 else -1 for n, k in states])
    k_of = np.array([k for _, k in states])
    return states, idx, up, dn, k_of


def penalty_vector(k_of, N, c):
    if c["Q_min_frac"] is None:
        return np.zeros(len(k_of))
    top = c["K"] if c["top_price"] is None else c["top_price"]
    Q_tot = N * c["DCQ"] + k_of * c["d"] * c["DCQ"]
    return top * np.maximum(c["Q_min_frac"] * N * c["DCQ"] - Q_tot, 0.0)


def lsmc_backward(S, c, r, dt, X=None):
    # Estimate the optimal exercise policy by LSMC on paths S (paths, N).
    # Returns the policy (regression coefficients) and the in-sample value.
    M, N = S.shape
    K, DCQ, d = c["K"], c["DCQ"], c["d"]
    disc = np.exp(-r * dt)
    states, idx, up, dn, k_of = build_states(c["n_swings"])
    pen = penalty_vector(k_of, N, c)

    V = np.tile(-pen, (M, 1))          # value-to-go after the last day
    coefs = [None] * N
    for i in range(N - 1, -1, -1):
        if i == N - 1:
            C_hat = V.copy()           # penalty is known: no regression
        else:
            V *= disc
            A = features(S[:, i], K, None if X is None else X[:, i])
            coefs[i], *_ = np.linalg.lstsq(A, V, rcond=None)
            C_hat = A @ coefs[i]
        cf = d * DCQ * (S[:, i] - K)   # cash of a +20% swing
        V_new = V.copy()
        for j, (n, k) in enumerate(states):
            if n == 0:
                continue
            ju, jd = up[j], dn[j]
            a = np.column_stack([C_hat[:, j], cf + C_hat[:, ju],
                                 -cf + C_hat[:, jd]]).argmax(axis=1)
            V_new[:, j] = np.select([a == 1, a == 2],
                                    [cf + V[:, ju], -cf + V[:, jd]], V[:, j])
        V = V_new

    flex = V[:, idx[(c["n_swings"], 0)]] * disc
    policy = dict(coefs=coefs, pen=pen, up=up, dn=dn, k_of=k_of,
                  j0=idx[(c["n_swings"], 0)])
    return policy, flex.mean(), flex.std(ddof=1) / np.sqrt(M)


def apply_policy(S, policy, c, r, dt, X=None):
    # Apply the LSMC policy along the paths. Returns actions (-1/0/+1), volumes,
    # discounted flexibility payoff per path, final net swings k.
    M, N = S.shape
    K, DCQ, d = c["K"], c["DCQ"], c["d"]
    up, dn, pen, coefs = policy["up"], policy["dn"], policy["pen"], policy["coefs"]
    disc_t = np.exp(-r * dt * np.arange(1, N + 1))
    rows = np.arange(M)
    j = np.full(M, policy["j0"])
    act = np.zeros((M, N), dtype=int)
    for i in range(N):
        if i == N - 1:
            C_hat = np.broadcast_to(-pen, (M, len(pen)))
        else:
            C_hat = features(S[:, i], K, None if X is None else X[:, i]) @ coefs[i]
        cf = d * DCQ * (S[:, i] - K)
        ju, jd = up[j], dn[j]
        can = ju >= 0
        est = np.column_stack([
            C_hat[rows, j],
            np.where(can, cf + C_hat[rows, np.maximum(ju, 0)], -np.inf),
            np.where(can, -cf + C_hat[rows, np.maximum(jd, 0)], -np.inf)])
        a = est.argmax(axis=1)
        act[:, i] = np.select([a == 1, a == 2], [1, -1], 0)
        j = np.select([a == 1, a == 2], [ju, jd], j)
    flex = (act * d * DCQ * (S - K) * disc_t).sum(axis=1) - pen[j] * disc_t[-1]
    q = DCQ * (1 + d * act)
    return dict(act=act, q=q, flex=flex, k_final=policy["k_of"][j],
                pen_paid=pen[j] > 0)


def perfect_foresight(S, c, r, dt):
    N = S.shape[1]
    disc_t = np.exp(-r * dt * np.arange(1, N + 1))
    cf = c["d"] * c["DCQ"] * np.abs(S - c["K"]) * disc_t
    return (-np.sort(-cf, axis=1)[:, :c["n_swings"]]).sum(axis=1).mean()


def price(S_tr, S_te, c, r, dt, X_tr=None, X_te=None):
    policy, v_in, se_in = lsmc_backward(S_tr, c, r, dt, X_tr)
    out = apply_policy(S_te, policy, c, r, dt, X_te)
    disc_t = np.exp(-r * dt * np.arange(1, S_te.shape[1] + 1))
    fwd = c["DCQ"] * ((S_te - c["K"]) * disc_t).sum(axis=1)
    return dict(policy=policy, out=out, flex_in=v_in, flex=out["flex"].mean(),
                flex_se=out["flex"].std(ddof=1) / np.sqrt(len(S_te)),
                fwd=fwd.mean(), total=(fwd + out["flex"]).mean(),
                total_se=(fwd + out["flex"]).std(ddof=1) / np.sqrt(len(S_te)),
                p_top=out["pen_paid"].mean())


if __name__ == "__main__":
    contract = dict(K=3.20, DCQ=10_000, n_swings=10, d=0.20,
                    Q_min_frac=None, top_price=None)
    S0, r, kappa, sigma, T, N, M = 3.20, 0.02, 15.0, 1.6, 1/12, 30, 20_000
    dt = T / N
    theta = theta_fwd(S0, kappa, r, T)
    S_train = ou_paths(S0, kappa, theta, sigma, dt, N, M, seed=123)[:, 1:]
    S_test = ou_paths(S0, kappa, theta, sigma, dt, N, M, seed=456)[:, 1:]
    res = price(S_train, S_test, contract, r, dt)
    print(f"theta = {theta:.4f}")
    print(f"Flexibility (out-of-sample): {res['flex']:,.0f} +/- {res['flex_se']:,.0f}")
    print(f"Upper bound (perfect foresight): {perfect_foresight(S_test, contract, r, dt):,.0f}")
