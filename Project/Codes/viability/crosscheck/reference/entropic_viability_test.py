"""
Test of the "first method" (Section 1): entropic risk of the discounted return,
for a 1D double integrator on an integer grid.

State  x = (p, v),  p in {0..30},  v in {-10..10}
Action a in {-3,...,3}  (integer acceleration)
Dynamics with time step dt (default 0.5):
    v_c = clip(v + a*dt, -10, 10)
    p_c = clip(p + v*dt,  0, 30)     (use --semi-implicit for p_c = clip(p + v_c*dt))
The continuous next state (p_c, v_c) may lie between grid points. Each coordinate
is split separately by its 1D barycentric (linear-interpolation) weights: e.g.
p_c = 12.5 goes to p=12 w.p. 0.5 and p=13 w.p. 0.5, independently of the same
split for v_c. So a transition has up to 4 grid successors with bilinear weights.
With dt = 1 every next state is on the grid and the dynamics are deterministic.
Unsafe set U = {p = 30}.  Cost: l(x) = -1 on U, 0 elsewhere (so l <= 0, Assumption 1).

Method (Propositions 5-7):
    Q_0      = Q*_P                       (risk-neutral optimal Q, by value iteration)
    Q_{k+1}  = T^{lambda_{k+1}} Q_k,      lambda_k = gamma^{-k}
    (T^lam Q)(x,a) = l(x) - (1/lam) log sum_x' P(x'|x,a) exp(-gamma*lam*max_b Q(x',b))
    flag (x,a) as NOT viable as soon as  Q_k(x,a) < -gamma^k * c_gamma,
    c_gamma = gamma^2 * Delta_l^2 / (8 (1-gamma)^2).

Ground truth: the almost-sure viability kernel, computed exactly by the
fixed-point recursion K_{j+1} = {x in K_j : exists a, supp P(.|x,a) subset K_j}.

Checks:
  * no false alarms: every flagged pair is truly non-viable (Prop. 7(ii));
  * completeness: every non-viable pair is eventually flagged (Prop. 7(iii)).

Optional noise (--slip q): with probability q the applied acceleration is
a-1 or a+1 (q/2 each, clipped to [-3,3]); this makes the entropic risk differ
from the risk-neutral value.
"""

import argparse

import numpy as np
from scipy.special import logsumexp

P_MAX, V_MIN, V_MAX = 30, -10, 10
ACTIONS = np.arange(-3, 4)


# ----------------------------------------------------------------------------- model
def split_1d(z):
    """Barycentric weights of z w.r.t. its two neighbouring integers: [(point, weight), ...]."""
    lo = int(np.floor(z + 1e-12))
    w_hi = z - lo
    if w_hi < 1e-12:
        return [(lo, 1.0)]
    return [(lo, 1.0 - w_hi), (lo + 1, w_hi)]


def build_model(slip=0.0, semi_implicit=False, dt=0.5):
    ps = np.arange(0, P_MAX + 1)
    vs = np.arange(V_MIN, V_MAX + 1)
    nP, nV, nA = len(ps), len(vs), len(ACTIONS)
    nS = nP * nV
    idx = lambda p, v: p * nV + (v - V_MIN)

    # Sparse transitions: succ[s, a, j] = successor index, prob[s, a, j] = probability
    # (padding entries have probability 0).
    table = {}
    for p in ps:
        for v in vs:
            for ai, a in enumerate(ACTIONS):
                outcomes = [(a, 1.0 - slip)]
                if slip > 0:
                    outcomes += [(max(a - 1, -3), slip / 2), (min(a + 1, 3), slip / 2)]
                dist = {}
                for a_eff, pr in outcomes:
                    v_c = float(np.clip(v + a_eff * dt, V_MIN, V_MAX))
                    p_c = float(
                        np.clip(p + (v_c if semi_implicit else v) * dt, 0, P_MAX)
                    )
                    for p2, wp in split_1d(p_c):
                        for v2, wv in split_1d(v_c):
                            key = idx(p2, v2)
                            dist[key] = dist.get(key, 0.0) + pr * wp * wv
                table[idx(p, v), ai] = dist
    width = max(len(d) for d in table.values())
    succ = np.zeros((nS, nA, width), dtype=int)
    prob = np.zeros((nS, nA, width))
    for (s, ai), dist in table.items():
        for j, (s2, pr) in enumerate(dist.items()):
            succ[s, ai, j] = s2
            prob[s, ai, j] = pr

    ell = np.zeros(nS)
    unsafe = np.zeros(nS, dtype=bool)
    for v in vs:
        unsafe[idx(P_MAX, v)] = True
    ell[unsafe] = -1.0
    return (succ, prob), ell, unsafe, (nP, nV, nA)


# ------------------------------------------------------------------ ground truth
def all_successors_in(P, K):
    """(nS, nA) boolean: every successor with positive probability lies in K."""
    succ, prob = P
    return np.all(K[succ] | (prob == 0), axis=2)


def viability_kernel(P, unsafe):
    """Largest set K outside U such that some action keeps the next state in K surely."""
    K = ~unsafe
    while True:
        K_new = K & all_successors_in(P, K).any(axis=1)
        if np.array_equal(K_new, K):
            return K
        K = K_new


def viable_pairs(P, unsafe, K):
    """(x,a) viable iff x not unsafe and supp P(.|x,a) subset K."""
    return (~unsafe)[:, None] & all_successors_in(P, K)


# ------------------------------------------------------------------- the method
def risk_neutral_Q(P, ell, gamma, tol=1e-13, max_iter=100_000):
    succ, prob = P
    Q = np.zeros(succ.shape[:2])
    for _ in range(max_iter):
        Q_new = ell[:, None] + gamma * np.sum(prob * Q.max(axis=1)[succ], axis=2)
        if np.max(np.abs(Q_new - Q)) < tol:
            return Q_new
        Q = Q_new
    raise RuntimeError("risk-neutral value iteration did not converge")


def T_lambda(Q, P, ell, gamma, lam):
    """(T^lam Q)(x,a) = l(x) - (1/lam) log sum_x' P(x'|x,a) exp(-gamma*lam*max_b Q(x',b))."""
    succ, prob = P
    m = Q.max(axis=1)  # (nS,)
    with np.errstate(divide="ignore"):
        logp = np.log(prob)  # -inf on padding entries
    lse = logsumexp(
        logp - gamma * lam * m[succ], axis=2
    )  # numerically stable for huge lam
    return ell[:, None] - lse / lam


def run_method(P, ell, gamma, n_iter):
    d_ell = ell.max() - ell.min()
    c_gamma = gamma**2 * d_ell**2 / (8 * (1 - gamma) ** 2)
    Q = risk_neutral_Q(P, ell, gamma)
    flagged = np.zeros(Q.shape, dtype=bool)
    first_flag = np.full(Q.shape, -1)
    history = []
    for k in range(n_iter + 1):
        if k > 0:
            Q = T_lambda(Q, P, ell, gamma, gamma ** (-k))
        new = (Q < -(gamma**k) * c_gamma) & ~flagged
        first_flag[new] = k
        flagged |= new
        history.append(flagged.sum())
    return Q, flagged, first_flag, np.array(history), c_gamma


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument(
        "--iters", type=int, default=150, help="number of risk-increasing iterations k"
    )
    ap.add_argument(
        "--slip",
        type=float,
        default=0.0,
        help="action-slip probability (0 = deterministic)",
    )
    ap.add_argument(
        "--dt",
        type=float,
        default=0.5,
        help="time step (1.0 = original deterministic model)",
    )
    ap.add_argument(
        "--semi-implicit",
        action="store_true",
        help="use p' = p + v' instead of p' = p + v",
    )
    ap.add_argument(
        "--plot",
        default="entropic_viability_test.png",
        help="output figure ('' to skip)",
    )
    args = ap.parse_args()

    P, ell, unsafe, (nP, nV, nA) = build_model(args.slip, args.semi_implicit, args.dt)
    K = viability_kernel(P, unsafe)
    truth_viable = viable_pairs(P, unsafe, K)
    truth_nonviable = ~truth_viable

    _Q, flagged, first_flag, history, c_gamma = run_method(
        P, ell, args.gamma, args.iters
    )

    false_alarms = flagged & truth_viable
    missed = truth_nonviable & ~flagged

    print(
        f"dt={args.dt}, gamma={args.gamma}, slip={args.slip}, iterations={args.iters}, c_gamma={c_gamma:.3f}"
    )
    print(f"states: {nP * nV}, state-action pairs: {nP * nV * nA}")
    print(f"viable states (ground truth):      {K.sum()} / {nP * nV}")
    print(f"non-viable pairs (ground truth):   {truth_nonviable.sum()}")
    print(f"flagged non-viable by the method:  {flagged.sum()}")
    print(
        f"false alarms (flagged but viable): {false_alarms.sum()}   <- must be 0 (Prop. 7(ii))"
    )
    print(f"missed (non-viable, not flagged):  {missed.sum()}")
    if flagged.any():
        print(f"latest first-flag iteration k:     {first_flag[flagged].max()}")
    for k in sorted({0, 5, 10, 20, 30, 50, 100, args.iters}):
        if k <= args.iters:
            print(f"  k={k:4d}: flagged {history[k]:5d}")

    if args.plot:
        import warnings

        import matplotlib

        matplotlib.use("Agg")  # file output only, no GUI backend
        with warnings.catch_warnings():  # harmless Axes3D warning on some installs
            warnings.filterwarnings("ignore", message=".*Axes3D.*")
            import matplotlib.pyplot as plt

        state_truth = K.reshape(nP, nV)
        # a state is "certified viable" by the method if some action is never flagged
        state_method = (~flagged).any(axis=1).reshape(nP, nV) & ~unsafe.reshape(nP, nV)
        first_state = np.where(flagged.all(axis=1), first_flag.max(axis=1), -1).reshape(
            nP, nV
        )

        fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
        ext = [V_MIN - 0.5, V_MAX + 0.5, -0.5, P_MAX + 0.5]
        axs[0].imshow(
            state_truth, origin="lower", extent=ext, aspect="auto", cmap="Greens"
        )
        axs[0].set_title("Viability kernel (ground truth)")
        axs[1].imshow(
            state_method, origin="lower", extent=ext, aspect="auto", cmap="Greens"
        )
        axs[1].set_title(f"Not flagged after k={args.iters}")
        im = axs[2].imshow(
            np.ma.masked_less(first_state, 0),
            origin="lower",
            extent=ext,
            aspect="auto",
            cmap="viridis",
        )
        axs[2].set_title("Iteration k at which state is flagged")
        fig.colorbar(im, ax=axs[2])
        for ax in axs:
            ax.set_xlabel("velocity v")
            ax.set_ylabel("position p")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)

        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        ax2.plot(history, label="flagged pairs")
        ax2.axhline(
            truth_nonviable.sum(), color="k", ls="--", label="non-viable pairs (truth)"
        )
        ax2.set_xlabel("iteration k  (risk level $\\gamma^{-k}$)")
        ax2.set_ylabel("count")
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(args.plot.replace(".png", "_curve.png"), dpi=150)
        print(f"saved {args.plot} and {args.plot.replace('.png', '_curve.png')}")


if __name__ == "__main__":
    main()
