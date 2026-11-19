"""
Test of the Section 2 method (softmin relaxation with a safety margin) on the
same 1D double-integrator grid as entropic_viability_test.py.

Environment: imported from entropic_viability_test.py
    state (p, v), p in {0..30}, v in {-10..10}, a in {-3..3}, time step dt,
    barycentric splitting of the continuous next state; unsafe set p = 30.

Margin (Assumption 1 is dropped, l can be positive on the safe set):
    l(p, v) = ell_scale * (ell_offset - p)   on safe states   (default 29.5 - p)
    l(p, v) = ell_unsafe                    on unsafe states (default -20)
so l < 0 exactly on p = 30 and l is the distance to the wall otherwise.

Temperature schedule, defined directly through g = f^{-1}:
    g(s) = s + c*s/(1 + s^2),   0 < c < 8.
    g is a continuous odd bijection (g' >= 1 - c/8 > 0), g(0) = 0,
    g(s) > s for s > 0, and g(s) - s -> 0. These are exactly the Section 2
    conditions on f = g^{-1}. Along the schedule f is never evaluated:
    if beta_{k+1} = g(beta_k), then f(beta_{k+1}) = beta_k.

Method (Theorem 5A):
    beta_{k+1} = g(beta_k),   V_{k+1} = T^{beta_{k+1}} V_k   (uses f(beta_{k+1}) = beta_k),
    (T^beta V)(x) = -(1/beta) ln min_a [ e^{-beta l(x)} + gamma E[e^{-f(beta) V(X_1)} | x, a] ].
    V_k -> V*_inf, with ||V_k - V*(beta_k)|| <= (beta_0/beta_k) ||V_0 - V*(beta_0)||.

Classification after the last iterate:
    V_k(x) >  tol   -> "safe"
    V_k(x) < -eps   -> "unsafe"
    otherwise       -> "gray zone"

Ground truth:
    V*_inf(x) = sup_pi essinf min_t l(X_t). Because every transition has finite
    support, this is the value of the safety game
        W(x) = min( l(x), max_a min_{x' in supp P(.|x,a)} W(x') ),
    computed exactly by monotone iteration from W = l. Viable <=> V*_inf >= 0.
"""

import argparse

import numpy as np
from entropic_viability_test import P_MAX, V_MAX, V_MIN, build_model, viability_kernel
from scipy.special import logsumexp


# --------------------------------------------------------------- temperature map
def make_g(c):
    """g = f^{-1}, defined directly: g(s) = s + c s / (1 + s^2)."""
    if not 0 < c < 8:
        raise ValueError("need 0 < c < 8 so that g is strictly increasing")
    return lambda s: s + c * s / (1.0 + s * s)


# ------------------------------------------------------------------ ground truth
def exact_margin_value(P, ell):
    """Greatest fixed point of W = min(l, max_a min_{supp} W), from W_0 = l."""
    succ, prob = P
    W = ell.copy()
    while True:
        worst = np.where(prob > 0, W[succ], np.inf).min(axis=2)  # (nS, nA)
        W_new = np.minimum(ell, worst.max(axis=1))
        if np.array_equal(W_new, W):
            return W
        W = W_new


# ---------------------------------------------------------------- the operator
def T_beta(V, P, ell, gamma, beta, f_beta):
    """(T^beta V)(x) = -(1/beta) ln min_a [e^{-beta l(x)} + gamma sum P e^{-f(beta) V(x')}],
    evaluated in the log domain so that large beta does not overflow."""
    succ, prob = P
    with np.errstate(divide="ignore"):
        logp = np.log(prob)
    log_cont = np.log(gamma) + logsumexp(logp - f_beta * V[succ], axis=2)  # (nS, nA)
    log_terms = np.logaddexp(-beta * ell[:, None], log_cont)  # (nS, nA)
    return -log_terms.min(axis=1) / beta


def classify(V, tol, eps):
    lab = np.zeros(V.shape, dtype=int)  # 0 = gray
    lab[V > tol] = 1  # safe
    lab[V < -eps] = -1  # unsafe
    return lab


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--slip", type=float, default=0.0)
    ap.add_argument(
        "--c", type=float, default=4.0, help="schedule g(s)=s+c*s/(1+s^2), 0<c<8"
    )
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument(
        "--beta-max", type=float, default=200.0, help="stop when beta_k exceeds this"
    )
    ap.add_argument("--max-iters", type=int, default=200_000)
    ap.add_argument(
        "--init",
        choices=["ell", "zero", "min", "exact"],
        default="ell",
        help="initial V_0: l (default), 0, min l, or the exact V*_inf",
    )
    ap.add_argument(
        "--tol", type=float, default=0.25, help="V_k > tol  -> flagged safe"
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=None,
        help="V_k < -eps -> flagged unsafe (default: tol)",
    )
    ap.add_argument("--ell-offset", type=float, default=29.5)
    ap.add_argument("--ell-scale", type=float, default=1.0)
    ap.add_argument(
        "--ell-unsafe",
        type=float,
        default=-20.0,
        help="value of l on unsafe states (< 0)",
    )
    ap.add_argument(
        "--plot",
        default="softmin_viability_test.png",
        help="output figure ('' to skip)",
    )
    args = ap.parse_args()
    eps = args.tol if args.eps is None else args.eps

    P, _, unsafe, (nP, nV, _nA) = build_model(args.slip, dt=args.dt)
    p_of_state = np.repeat(np.arange(nP), nV).astype(float)
    ell = args.ell_scale * (args.ell_offset - p_of_state)
    ell[unsafe] = args.ell_unsafe  # fixed value on the unsafe set
    assert np.all((ell < 0) == unsafe), (
        "margin must be negative exactly on the unsafe set"
    )

    K = viability_kernel(P, unsafe)
    V_inf = exact_margin_value(P, ell)
    assert np.array_equal(V_inf >= 0, K), (
        "V*_inf >= 0 should coincide with the viability kernel"
    )

    g = make_g(args.c)
    beta = args.beta0
    V = {
        "ell": ell.copy(),  # V_0 = l (default)
        "zero": np.zeros_like(ell),
        "min": np.full_like(ell, ell.min()),  # pessimistic constant
        "exact": V_inf.copy(),
    }[args.init]  # oracle start, for comparison
    near = np.abs(V_inf) <= 2.0
    log_k, log_beta, log_err, log_err_near, log_counts = [], [], [], [], []
    k = 0
    while beta < args.beta_max and k < args.max_iters:
        beta_prev, beta = beta, g(beta)
        V = T_beta(V, P, ell, args.gamma, beta, beta_prev)  # f(beta) = beta_prev
        k += 1
        if k % 10 == 0 or beta >= args.beta_max:
            lab = classify(V, args.tol, eps)
            log_k.append(k)
            log_beta.append(beta)
            log_err.append(np.max(np.abs(V - V_inf)))
            log_err_near.append(np.max(np.abs(V - V_inf)[near]))
            log_counts.append(((lab == 1).sum(), (lab == 0).sum(), (lab == -1).sum()))

    lab = classify(V, args.tol, eps)
    safe_wrong = (lab == 1) & ~K
    unsafe_wrong = (lab == -1) & K
    err = np.abs(V - V_inf)

    print(
        f"init={args.init}, dt={args.dt}, gamma={args.gamma}, slip={args.slip}, g(s)=s+{args.c}s/(1+s^2), "
        f"tol={args.tol}, eps={eps}"
    )
    print(
        f"iterations k={k}, final beta_k={beta:.2f}, contraction modulus f(beta)/beta={beta_prev / beta:.5f}"
    )
    print(f"viable states (truth): {K.sum()} / {K.size}")
    print(
        f"flagged safe:   {(lab == 1).sum():4d}   of which NOT viable: {safe_wrong.sum()}"
    )
    print(
        f"flagged unsafe: {(lab == -1).sum():4d}   of which viable:     {unsafe_wrong.sum()}"
    )
    print(
        f"gray zone:      {(lab == 0).sum():4d}   (viable {((lab == 0) & K).sum()}, "
        f"non-viable {((lab == 0) & ~K).sum()})"
    )
    print(
        f"max |V_k - V*_inf|: all states {err.max():.3f}; states with |V*_inf| <= 2: {err[near].max():.3f}"
    )
    worst = np.argmax(err)
    print(
        f"largest error at (p, v) = ({worst // nV}, {worst % nV + V_MIN}): "
        f"V_k = {V[worst]:.3f}, V*_inf = {V_inf[worst]:.3f}"
    )

    if args.plot:
        import warnings

        import matplotlib

        matplotlib.use("Agg")  # file output only, no GUI backend
        with warnings.catch_warnings():  # harmless Axes3D warning on some installs
            warnings.filterwarnings("ignore", message=".*Axes3D.*")
            import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        ext = [V_MIN - 0.5, V_MAX + 0.5, -0.5, P_MAX + 0.5]
        g = lambda z: z.reshape(nP, nV)
        vlim = 3.0  # colour range clipped to [-3, 3] to show the boundary region
        fig, axs = plt.subplots(1, 4, figsize=(19, 4.6))
        for ax, Z, title in [
            (axs[0], V_inf, r"Exact $V^*_\infty$ (colours clipped to $\pm3$)"),
            (axs[1], V, rf"Iterate $V_k$ ($k$={k}, $\beta_k$={beta:.0f})"),
        ]:
            im = ax.imshow(
                g(Z),
                origin="lower",
                extent=ext,
                aspect="auto",
                cmap="RdBu",
                vmin=-vlim,
                vmax=vlim,
            )
            ax.contour(
                np.arange(V_MIN, V_MAX + 1),
                np.arange(P_MAX + 1),
                g(K.astype(float)),
                levels=[0.5],
                colors="k",
                linewidths=1,
            )
            ax.set_title(title)
            fig.colorbar(im, ax=ax)
        cmap = ListedColormap(["#c0392b", "#bdbdbd", "#2e86c1"])
        axs[2].imshow(
            g(lab),
            origin="lower",
            extent=ext,
            aspect="auto",
            cmap=cmap,
            vmin=-1,
            vmax=1,
        )
        axs[2].contour(
            np.arange(V_MIN, V_MAX + 1),
            np.arange(P_MAX + 1),
            g(K.astype(float)),
            levels=[0.5],
            colors="k",
            linewidths=1,
        )
        axs[2].set_title(
            "Classification (blue safe, gray zone, red unsafe)\nblack: true kernel boundary"
        )
        for ax in axs[:3]:
            ax.set_xlabel("velocity v")
            ax.set_ylabel("position p")
        axs[3].loglog(log_beta, log_err, label="all states")
        axs[3].loglog(
            log_beta, log_err_near, label=r"states with $|V^*_\infty| \leq 2$"
        )
        axs[3].axhline(args.tol, color="k", ls=":", lw=1, label="tol")
        axs[3].legend(fontsize=8)
        axs[3].set_xlabel(r"$\beta_k$")
        axs[3].set_ylabel(r"$\max |V_k - V^*_\infty|$")
        axs[3].set_title("Convergence")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"saved {args.plot}")


if __name__ == "__main__":
    main()
