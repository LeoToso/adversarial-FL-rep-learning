"""
Ablation Study: Baseline vs Linear Representation Learning FL
=============================================================================

TWO FIGURES, x-axis = T (iterations), multiple curves = different tau values:

  Figure 1 (baseline):      curves should be FLAT — baseline floor eps_theta
                             is independent of both T and tau.

  Figure 2 (rep-learning):  curves should DECAY with T, and the larger tau
                             the LOWER the floor they converge to — because
                             the dominant residual term is sigma_v^2*(dx*dy)/tau.

DESIGN (matching the paper):
  - theta_i* = h_i* @ B*  for both algorithms (same underlying problem).
  - For each (tau, seed): run ONE trajectory of length T_max.
    Both algorithms share the same random problem instance per (tau, seed).
  - Read the final iterate at each checkpoint T in T_vals -> monotone in T.
  - Step size: eta = eta_0 / sqrt(T_max)  fixed for all checkpoints.
  - Fresh tau i.i.d. samples every iteration (true SGD).
  - Byzantine clients inject sign-flipped messages; no momentum state for them.
  - B kept orthonormal via QR retraction: B^(t+1) = qf(B^(t) - eta * F^(t)).
  - Recovery for rep-learning at (h^(t+1), B^(t)) before B update.

CUSTOMISATION: edit STYLE and CFG at the top. No other changes needed.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")


# =============================================================================
# STYLE  <- all cosmetic parameters in one place
# =============================================================================
STYLE = dict(
    # figure size
    fig_w        = 7.0,
    fig_h        = 5.0,
    dpi          = 150,
    # lines
    lw           = 2.5,        # <- line thickness
    marker       = "o",
    marker_size  = 6,
    err_alpha    = 0.15,       # CI band transparency
    # fonts
    title_size   = 15,
    label_size   = 13,
    tick_size    = 11,
    legend_size  = 10,
    # colormap for tau curves (one colour per tau value)
    cmap         = "viridis",  # <- change to e.g. "plasma", "coolwarm", "Blues"
    # axis labels
    xlabel_T     = r"Iterations  $T$",
    ylabel       = r"Recovery  Error",
    # titles
    title_base   = r"Baseline Adversarial FL  —  varying $\tau$",
    title_rep    = r"Linear Rep. Learning FL  —  varying $\tau$",
    # legend title
    legend_title = r"$\tau$",
    # baseline heterogeneity ablation title
    title_base_het = r"Baseline Adversarial FL  —  varying $\varepsilon_\theta$  (fixed $\tau=100$)",
    # output directory — change to your local folder
    out_dir      = "./outputs",
)


# =============================================================================
# CONFIG  <- all hyper-parameters
# =============================================================================
CFG = dict(
    # ── problem dimensions ───────────────────────────────────────────────────
    dx            = 8,
    dy            = 3,
    r             = 3,        # representation rank (r << dx)
    sigma_v       = 0.3,      # label noise std
    R             = 1.0,      # covariate scale
    theta_bar     = 2.0,      # client parameter norm
    # ── heterogeneity ────────────────────────────────────────────────────────
    # heterogeneity=1.0: ||delta_i|| ~ ||h_bar|| (fully heterogeneous).
    # Baseline floor eps_theta ~ heterogeneity^2 * theta_bar^2.
    heterogeneity = 1.0,
    # ── optimisation ─────────────────────────────────────────────────────────
    eta_0         = 2.0,      # step size = eta_0 / sqrt(T_max); larger -> faster convergence
    beta          = 0.9,      # momentum
    # ── federation ───────────────────────────────────────────────────────────
    n_honest      = 50,
    f_frac        = 0.1,     # keep <= 1/4
    use_nnm       = True,
    # ── experiment grid ──────────────────────────────────────────────────────
    # tau_vals: one curve per value in each figure
    tau_vals      = [10, 25, 50, 100, 125],
    # T_vals: checkpoints read from each trajectory (must be <= T_max)
    T_vals        = [5, 10, 25, 50, 100, 200, 500, 1000],
    # seeds
    seeds         = list(range(5)),
    # ── baseline heterogeneity ablation (fixed tau, vary eps_theta) ──────────
    # heterogeneity values to sweep; eps_theta grows with this parameter.
    het_vals      = [0.1, 0.3, 0.5, 0.8, 1.2, 2],
    tau_for_het   = 100,   # fixed tau for this ablation
)
# T_max is derived automatically as max(T_vals)


# =============================================================================
# AGGREGATION: CWTM + NNM
# =============================================================================

def cwtm(G, f):
    n    = G.shape[0]
    trim = min(f, (n - 1) // 2)
    return np.sort(G, axis=0)[trim: n - trim].mean(axis=0)


def nnm(G, f):
    n, k = G.shape[0], G.shape[0] - f
    sq   = (G * G).sum(1)
    D    = sq[:, None] + sq[None, :] - 2 * (G @ G.T)
    nb   = np.argpartition(D, k, axis=1)[:, :k]
    return np.array([G[nb[i]].mean(0) for i in range(n)])


def robust_agg(G, f, use_nnm):
    if use_nnm and f > 0:
        G = nnm(G, f)
    return cwtm(G, f)


# =============================================================================
# PROBLEM SETUP
# =============================================================================

def make_problem(rng, n_honest, dx, dy, r, R, theta_bar, heterogeneity):
    """
    B* : shared representation (orthonormal rows).
    h_i* = h_bar + delta_i  where ||delta_i|| ~ heterogeneity * theta_bar.
    theta_i* = h_i* @ B*  (same for both algorithms).
    """
    Q, _   = np.linalg.qr(rng.standard_normal((dx, r)))
    B_star = Q.T[:r, :]

    h_bar = rng.standard_normal((dy, r))
    h_bar = theta_bar * h_bar / (np.linalg.norm(h_bar) + 1e-12)

    h_stars, theta_stars = [], []
    for _ in range(n_honest):
        delta = rng.standard_normal((dy, r))
        delta = heterogeneity * theta_bar * delta / (np.linalg.norm(delta) + 1e-12)
        h     = h_bar + delta
        h_stars.append(h)
        theta_stars.append(h @ B_star)

    return theta_stars, h_stars, B_star


def model_heterogeneity(theta_stars):
    """
    eps_theta = (1/|H|^2) sum_{i,j in H} ||theta_j* - theta_i*||^2
    Exact definition from the paper (screenshot).
    """
    T  = np.stack(theta_stars, axis=0)          # (|H|, dy, dx)
    d  = T[:, None] - T[None, :]                # (|H|, |H|, dy, dx)
    return float(np.mean(np.sum(d**2, axis=(2, 3))))


def draw_batch(rng, param, tau, dx, R, sigma_v):
    X = rng.standard_normal((dx, tau)) * (R / np.sqrt(dx))
    V = rng.standard_normal((param.shape[0], tau)) * sigma_v
    return X, param @ X + V


def solve_head(B, X, Y):
    Z = B @ X
    return Y @ Z.T @ np.linalg.inv(Z @ Z.T + 1e-8 * np.eye(Z.shape[0]))


# =============================================================================
# BYZANTINE ATTACK  —  reverse-gradient (sign-flip)
# =============================================================================

def byz_msgs(honest_grads_flat):
    """
    Reverse-gradient attack: each adversary sends the negation of its own
    honest gradient (the gradient it *would* have sent).
    honest_grads_flat : list of f flat gradient vectors, one per adversary,
                        computed from their own local data at the current iterate.
    This is the canonical attack in the Byzantine FL literature and matches
    the adversarial model in the paper.
    """
    return [-g for g in honest_grads_flat]


# =============================================================================
# SIMULATIONS
# =============================================================================

def run_baseline(rng, theta_stars, tau, T, f, dx, dy, R, sigma_v,
                 eta, beta, use_nnm):
    """
    Returns (T,) recovery curve.
    Adversaries use the reverse-gradient attack: they compute the gradient
    they would honestly send and return its negation, directly counteracting
    the honest update direction.  Each adversary is assigned a ground-truth
    parameter drawn from the same distribution as honest clients.
    """
    n_honest    = len(theta_stars)
    theta       = rng.standard_normal((dy, dx)) * 0.1
    mo          = [np.zeros((dy, dx)) for _ in range(n_honest)]
    # adversary ground-truth parameters (same distribution as honest clients)
    theta_stars_adv = [theta_stars[i % n_honest] for i in range(f)]
    curve       = []

    for _ in range(T):
        # honest gradients + momentum
        hg = []
        for i, th_i in enumerate(theta_stars):
            X, Y  = draw_batch(rng, th_i, tau, dx, R, sigma_v)
            g     = 2 * (theta @ X - Y) @ X.T / tau
            mo[i] = beta * mo[i] + (1 - beta) * g
            hg.append(mo[i].flatten())

        # reverse-gradient attack: adversary computes honest gradient, sends negation
        adv_grads = []
        for th_adv in theta_stars_adv:
            X_a, Y_a = draw_batch(rng, th_adv, tau, dx, R, sigma_v)
            g_adv    = 2 * (theta @ X_a - Y_a) @ X_a.T / tau
            adv_grads.append(g_adv.flatten())

        all_msgs = np.array(hg + byz_msgs(adv_grads))
        agg      = robust_agg(all_msgs, f, use_nnm)
        theta    = theta - eta * agg.reshape(dy, dx)
        curve.append(np.mean([np.linalg.norm(theta - th)**2
                               for th in theta_stars]))
    return np.array(curve)


def run_rep(rng, h_stars, B_star, tau, T, f, dx, dy, r, R, sigma_v,
            eta, beta, use_nnm):
    """
    Returns (T,) recovery curve. Metric before B update (paper convention).
    Adversaries use the reverse-gradient attack: they compute the gradient
    w.r.t. B they would honestly send and return its negation.
    """
    n_honest    = len(h_stars)
    Q, _        = np.linalg.qr(rng.standard_normal((dx, r)))
    B           = Q.T[:r, :]
    mo_B        = [np.zeros((r, dx)) for _ in range(n_honest)]
    # adversary heads (same distribution as honest clients)
    h_stars_adv = [h_stars[i % n_honest] for i in range(f)]
    curve       = []

    for _ in range(T):
        data  = [draw_batch(rng, h_s @ B_star, tau, dx, R, sigma_v)
                 for h_s in h_stars]
        heads = [solve_head(B, X, Y) for X, Y in data]

        curve.append(np.mean([np.linalg.norm(h @ B - h_s @ B_star)**2
                               for h, h_s in zip(heads, h_stars)]))

        hg = []
        for i, ((X, Y), h) in enumerate(zip(data, heads)):
            g       = 2 * h.T @ (h @ B @ X - Y) @ X.T / tau
            mo_B[i] = beta * mo_B[i] + (1 - beta) * g
            hg.append(mo_B[i].flatten())

        # reverse-gradient attack: adversary computes honest gradient, sends negation
        adv_grads = []
        for h_adv in h_stars_adv:
            X_a, Y_a  = draw_batch(rng, h_adv @ B_star, tau, dx, R, sigma_v)
            h_a       = solve_head(B, X_a, Y_a)
            g_adv     = 2 * h_a.T @ (h_a @ B @ X_a - Y_a) @ X_a.T / tau
            adv_grads.append(g_adv.flatten())

        all_msgs = np.array(hg + byz_msgs(adv_grads))
        agg      = robust_agg(all_msgs, f, use_nnm)
        B_new    = B - eta * agg.reshape(r, dx)
        Q, _     = np.linalg.qr(B_new.T)
        B        = Q.T[:r, :]

    return np.array(curve)


def run_rep_dist(rng, h_stars, B_star, tau, T, f, dx, dy, r, R, sigma_v,
                 eta, beta, use_nnm):
    """
    Same as run_rep but also records d(B^(t), B*) at every iteration.
    Returns:
      curve_rec  : (T,) parameter recovery
      curve_dist : (T,) subspace distance d(B^(t), B*)
    The subspace distance is recorded BEFORE the B update, matching the
    recovery metric convention and Definition C.1 in the paper.
    """
    n_honest    = len(h_stars)
    Q, _        = np.linalg.qr(rng.standard_normal((dx, r)))
    B           = Q.T[:r, :]
    mo_B        = [np.zeros((r, dx)) for _ in range(n_honest)]
    h_stars_adv = [h_stars[i % n_honest] for i in range(f)]
    curve_rec   = []
    curve_dist  = []

    for _ in range(T):
        data  = [draw_batch(rng, h_s @ B_star, tau, dx, R, sigma_v)
                 for h_s in h_stars]
        heads = [solve_head(B, X, Y) for X, Y in data]

        curve_rec.append(np.mean([np.linalg.norm(h @ B - h_s @ B_star)**2
                                   for h, h_s in zip(heads, h_stars)]))
        curve_dist.append(subspace_distance(B, B_star))

        hg = []
        for i, ((X, Y), h) in enumerate(zip(data, heads)):
            g       = 2 * h.T @ (h @ B @ X - Y) @ X.T / tau
            mo_B[i] = beta * mo_B[i] + (1 - beta) * g
            hg.append(mo_B[i].flatten())

        adv_grads = []
        for h_adv in h_stars_adv:
            X_a, Y_a  = draw_batch(rng, h_adv @ B_star, tau, dx, R, sigma_v)
            h_a       = solve_head(B, X_a, Y_a)
            g_adv     = 2 * h_a.T @ (h_a @ B @ X_a - Y_a) @ X_a.T / tau
            adv_grads.append(g_adv.flatten())

        all_msgs = np.array(hg + byz_msgs(adv_grads))
        agg      = robust_agg(all_msgs, f, use_nnm)
        B_new    = B - eta * agg.reshape(r, dx)
        Q, _     = np.linalg.qr(B_new.T)
        B        = Q.T[:r, :]

    return np.array(curve_rec), np.array(curve_dist)


# =============================================================================
# HELPERS
# =============================================================================

def compute_f(n_honest, f_frac):
    return min(max(0, int(np.floor(f_frac * n_honest))), n_honest // 3)


def subspace_distance(B, B_star):
    """
    d(B, B*) = ||B B*_perp^T||_2  (Definition C.1 in the paper).
    B_star_perp is the orthonormal complement of span(B*), obtained from QR.
    Both B and B_star have orthonormal rows (r x dx).
    """
    dx, r = B_star.shape[1], B_star.shape[0]
    # build B*_perp: complete B*^T to a full orthonormal basis, take last (dx-r) cols
    Q_full, _ = np.linalg.qr(np.vstack([B_star, np.random.randn(dx - r, dx)]).T)
    B_star_perp = Q_full[:, r:].T          # (dx-r, dx), orthonormal rows
    return float(np.linalg.norm(B @ B_star_perp.T, ord=2))


def ci95(arr, floor=1e-10):
    """Mean + 95% CI via t-distribution (standard in FL/optimisation papers)."""
    arr = np.asarray(arr, dtype=float)
    m   = arr.mean()
    se  = stats.sem(arr)
    h   = se * stats.t.ppf(0.975, df=max(len(arr) - 1, 1))
    return m, max(m - h, floor), m + h


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_all(cfg):
    """
    For each tau in tau_vals and each seed:
      - draw one problem instance
      - run baseline and rep-learning for T_max steps
      - store the full (T_max,) trajectory

    Returns:
      traj_base[tau_idx][seed_idx] : np.array of shape (T_max,)
      traj_rep [tau_idx][seed_idx] : np.array of shape (T_max,)
    """
    dx, dy, r     = cfg["dx"], cfg["dy"], cfg["r"]
    sv, R, tb     = cfg["sigma_v"], cfg["R"], cfg["theta_bar"]
    n_honest      = cfg["n_honest"]
    f             = compute_f(n_honest, cfg["f_frac"])
    T_max         = max(cfg["T_vals"])
    eta           = cfg["eta_0"] / np.sqrt(T_max)
    beta, use_nnm = cfg["beta"], cfg["use_nnm"]
    het           = cfg["heterogeneity"]

    print(f"Running:  T_max={T_max},  eta={eta:.4f},  |H|={n_honest},  "
          f"f={f},  het={het}")
    print(f"tau_vals = {cfg['tau_vals']},  seeds = {len(cfg['seeds'])}")

    traj_base = []
    traj_rep  = []

    for tau in cfg["tau_vals"]:
        tb_list, tr_list = [], []
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            ths, hs, Bs = make_problem(rng, n_honest, dx, dy, r, R, tb, het)

            tb_list.append(run_baseline(rng, ths, tau, T_max, f,
                                        dx, dy, R, sv, eta, beta, use_nnm))
            tr_list.append(run_rep(rng, hs, Bs, tau, T_max, f,
                                   dx, dy, r, R, sv, eta, beta, use_nnm))

        traj_base.append(tb_list)   # list of (T_max,) arrays
        traj_rep.append(tr_list)

        # print mean ± std (matches ci95 which uses mean)
        b_mn  = np.mean([c[-1] for c in tb_list])
        r_mn  = np.mean([c[-1] for c in tr_list])
        b_sd  = np.std([c[-1] for c in tb_list])
        r_sd  = np.std([c[-1] for c in tr_list])
        print(f"  tau={tau:5d}  base(T={T_max})={b_mn:.4f}±{b_sd:.4f}  "
              f"rep(T={T_max})={r_mn:.4f}±{r_sd:.4f}")

    return traj_base, traj_rep


# =============================================================================
# HETEROGENEITY ABLATION FOR BASELINE
# =============================================================================

def run_baseline_het(cfg):
    """
    Fixed tau = tau_for_het, fixed T trajectory, vary heterogeneity parameter.
    For each (het, seed): run one baseline trajectory of length T_max.
    Also compute the actual eps_theta for each (het, seed) so we can label
    curves by their true eps_theta value rather than the heterogeneity parameter.

    Returns:
      traj_het[het_idx][seed_idx] : np.array of shape (T_max,)
      eps_theta_vals[het_idx]     : mean eps_theta across seeds for that het
    """
    dx, dy, r     = cfg["dx"], cfg["dy"], cfg["r"]
    sv, R, tb     = cfg["sigma_v"], cfg["R"], cfg["theta_bar"]
    n_honest      = cfg["n_honest"]
    f             = compute_f(n_honest, cfg["f_frac"])
    T_max         = max(cfg["T_vals"])
    tau           = cfg["tau_for_het"]
    eta           = cfg["eta_0"] / np.sqrt(T_max)
    beta, use_nnm = cfg["beta"], cfg["use_nnm"]

    print(f"\nBaseline heterogeneity ablation:")
    print(f"  tau={tau}, T_max={T_max}, eta={eta:.4f}, |H|={n_honest}, f={f}")
    print(f"  het_vals = {cfg['het_vals']}")

    traj_het       = []
    eps_theta_vals = []

    for het in cfg["het_vals"]:
        tr_list = []
        eps_list = []
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            ths, hs, Bs = make_problem(rng, n_honest, dx, dy, r, R, tb, het)
            eps_list.append(model_heterogeneity(ths))
            tr_list.append(run_baseline(rng, ths, tau, T_max, f,
                                        dx, dy, R, sv, eta, beta, use_nnm))
        traj_het.append(tr_list)
        eps_mean = float(np.mean(eps_list))
        eps_theta_vals.append(eps_mean)
        b_mn  = np.mean([c[-1] for c in tr_list])
        b_sd  = np.std([c[-1] for c in tr_list])
        print(f"  het={het:.2f}  eps_theta={eps_mean:.4f}  "
              f"base(T={T_max})={b_mn:.4f}±{b_sd:.4f}")

    return traj_het, eps_theta_vals


# =============================================================================
# PLOTTING
# =============================================================================

def _new_ax(s):
    fig, ax = plt.subplots(figsize=(s["fig_w"], s["fig_h"]), dpi=s["dpi"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4)
    return fig, ax


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {path}")


def plot_T_curves(traj_list, tau_vals, T_vals, title, fname, s):
    """
    One curve per tau value.
    traj_list[tau_idx] = list of (T_max,) seed arrays.
    x-axis = T (log scale), y-axis = recovery (log scale).
    """
    T_vals  = sorted(T_vals)
    n_tau   = len(tau_vals)
    cmap    = plt.get_cmap(s["cmap"])
    colours = [cmap(i / max(n_tau - 1, 1)) for i in range(n_tau)]

    fig, ax = _new_ax(s)

    legend_handles = []
    for idx, (tau, colour) in enumerate(zip(tau_vals, colours)):
        curves = np.array(traj_list[idx])   # (n_seeds, T_max)

        # read final iterate at each checkpoint
        means, los, his = [], [], []
        for T in T_vals:
            vals = curves[:, T - 1]
            m, lo, hi = ci95(vals)
            means.append(m); los.append(lo); his.append(hi)

        means = np.array(means)
        los   = np.array(los)
        his   = np.array(his)

        ax.plot(T_vals, means,
                color=colour, lw=s["lw"],
                marker=s["marker"], markersize=s["marker_size"])
        ax.fill_between(T_vals, los, his,
                        color=colour, alpha=s["err_alpha"])

        legend_handles.append(
            Line2D([0], [0], color=colour, lw=s["lw"],
                   marker=s["marker"], markersize=s["marker_size"],
                   label=str(tau))
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlabel(s["xlabel_T"], fontsize=s["label_size"])
    ax.set_ylabel(s["ylabel"],   fontsize=s["label_size"])
    ax.tick_params(labelsize=s["tick_size"])
    ax.legend(handles=legend_handles,
              title=s["legend_title"],
              title_fontsize=s["legend_size"],
              fontsize=s["legend_size"],
              framealpha=0.9)

    _save(fig, os.path.join(s["out_dir"], fname))


def plot_baseline_het(traj_het, eps_theta_vals, T_vals, s):
    """
    Baseline ablation: x=T, one curve per eps_theta value (fixed tau).
    Curves should all be flat, converging to their respective eps_theta floor.
    Labels show the actual eps_theta value computed from the problem instance.
    """
    T_vals  = sorted(T_vals)
    n_het   = len(eps_theta_vals)
    cmap    = plt.get_cmap(s["cmap"])
    colours = [cmap(i / max(n_het - 1, 1)) for i in range(n_het)]

    fig, ax = _new_ax(s)

    legend_handles = []
    for idx, (eps, colour) in enumerate(zip(eps_theta_vals, colours)):
        curves = np.array(traj_het[idx])   # (n_seeds, T_max)

        means, los, his = [], [], []
        for T in T_vals:
            vals = curves[:, T - 1]
            m, lo, hi = ci95(vals)
            means.append(m); los.append(lo); his.append(hi)

        means = np.array(means)
        los   = np.array(los)
        his   = np.array(his)

        ax.plot(T_vals, means,
                color=colour, lw=s["lw"],
                marker=s["marker"], markersize=s["marker_size"])
        ax.fill_between(T_vals, los, his,
                        color=colour, alpha=s["err_alpha"])

        legend_handles.append(
            Line2D([0], [0], color=colour, lw=s["lw"],
                   marker=s["marker"], markersize=s["marker_size"],
                   label=f"{eps:.3f}")
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlabel(s["xlabel_T"],      fontsize=s["label_size"])
    ax.set_ylabel(s["ylabel"],        fontsize=s["label_size"])
    ax.tick_params(labelsize=s["tick_size"])
    ax.legend(handles=legend_handles,
              title=r"$\epsilon_\theta$",
              title_fontsize=s["legend_size"],
              fontsize=s["legend_size"],
              framealpha=0.9)

    _save(fig, os.path.join(s["out_dir"], "ablation_baseline_het.pdf"))


def plot_panel(traj_base, traj_rep, tau_vals, T_vals, cfg, s):
    """Side-by-side panel of both figures."""
    T_vals  = sorted(T_vals)
    n_tau   = len(tau_vals)
    cmap    = plt.get_cmap(s["cmap"])
    colours = [cmap(i / max(n_tau - 1, 1)) for i in range(n_tau)]

    fig, axes = plt.subplots(1, 2,
                             figsize=(s["fig_w"] * 2 + 0.6, s["fig_h"]),
                             dpi=s["dpi"])
    titles = [s["title_base"], s["title_rep"]]

    for ax, traj_list, title in zip(axes, [traj_base, traj_rep], titles):
        legend_handles = []
        for idx, (tau, colour) in enumerate(zip(tau_vals, colours)):
            curves = np.array(traj_list[idx])
            means, los, his = [], [], []
            for T in T_vals:
                vals = curves[:, T - 1]
                m, lo, hi = ci95(vals)
                means.append(m); los.append(lo); his.append(hi)

            means = np.array(means)
            los   = np.array(los)
            his   = np.array(his)

            ax.plot(T_vals, means,
                    color=colour, lw=s["lw"],
                    marker=s["marker"], markersize=s["marker_size"])
            ax.fill_between(T_vals, los, his,
                            color=colour, alpha=s["err_alpha"])
            legend_handles.append(
                Line2D([0], [0], color=colour, lw=s["lw"],
                       marker=s["marker"], markersize=s["marker_size"],
                       label=str(tau))
            )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.set_xlabel(s["xlabel_T"], fontsize=s["label_size"])
        ax.set_ylabel(s["ylabel"],   fontsize=s["label_size"])
        ax.tick_params(labelsize=s["tick_size"])
        ax.legend(handles=legend_handles,
                  title=s["legend_title"],
                  title_fontsize=s["legend_size"],
                  fontsize=s["legend_size"],
                  framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", alpha=0.4)


    _save(fig, os.path.join(s["out_dir"], "ablation_panel.pdf"))


# =============================================================================
# SUBSPACE DISTANCE EXPERIMENT
# =============================================================================

def run_subspace_dist(cfg):
    """
    Fixed tau = tau_for_het (reused as the fixed tau for this plot),
    run run_rep_dist for T_max steps per seed.
    Returns traj_dist : (n_seeds, T_max) array of subspace distances.
    """
    dx, dy, r     = cfg["dx"], cfg["dy"], cfg["r"]
    sv, R, tb     = cfg["sigma_v"], cfg["R"], cfg["theta_bar"]
    n_honest      = cfg["n_honest"]
    f             = compute_f(n_honest, cfg["f_frac"])
    T_max         = max(cfg["T_vals"])
    tau           = cfg["tau_for_het"]      # fixed tau for this plot
    eta           = cfg["eta_0"] / np.sqrt(T_max)
    beta, use_nnm = cfg["beta"], cfg["use_nnm"]
    het           = cfg["heterogeneity"]

    print(f"\nSubspace distance:  tau={tau}, T_max={T_max}, "
          f"eta={eta:.4f}, |H|={n_honest}, f={f}")

    traj_dist = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        ths, hs, Bs = make_problem(rng, n_honest, dx, dy, r, R, tb, het)
        _, dist = run_rep_dist(rng, hs, Bs, tau, T_max, f,
                               dx, dy, r, R, sv, eta, beta, use_nnm)
        traj_dist.append(dist)

    traj_dist = np.array(traj_dist)   # (n_seeds, T_max)
    print(f"  d(B^(0), B*) mean = {traj_dist[:, 0].mean():.4f}")
    print(f"  d(B^(T), B*) mean = {traj_dist[:, -1].mean():.4f}")
    return traj_dist


def plot_subspace_dist(traj_dist, T_vals, tau, s):
    """
    Plot mean subspace distance d(B^(t), B*) over iterations T,
    read at checkpoints T_vals from a single trajectory per seed.
    """
    T_vals  = sorted(T_vals)
    colour  = "#4E79A7"

    means, los, his = [], [], []
    for T in T_vals:
        vals = traj_dist[:, T - 1]
        m, lo, hi = ci95(vals)
        means.append(m); los.append(lo); his.append(hi)

    means = np.array(means)
    los   = np.array(los)
    his   = np.array(his)

    fig, ax = _new_ax(s)
    ax.plot(T_vals, means, color=colour, lw=s["lw"],
            marker=s["marker"], markersize=s["marker_size"])
    ax.fill_between(T_vals, los, his, color=colour, alpha=s["err_alpha"])

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlabel(s["xlabel_T"],    fontsize=s["label_size"])
    ax.set_ylabel("Subspace Distance", fontsize=s["label_size"])
    ax.tick_params(labelsize=s["tick_size"])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save(fig, os.path.join(s["out_dir"], "subspace_distance.pdf"))


# =============================================================================
# MAIN
# =============================================================================

def main():
    s = STYLE
    os.makedirs(s["out_dir"], exist_ok=True)

    # run all trajectories
    traj_base, traj_rep = run_all(CFG)

    # individual figures
    print("\nPlotting ...")
    plot_T_curves(traj_base, CFG["tau_vals"], CFG["T_vals"],
                  title=s["title_base"],
                  fname="ablation_baseline.pdf",
                  s=s)

    plot_T_curves(traj_rep, CFG["tau_vals"], CFG["T_vals"],
                  title=s["title_rep"],
                  fname="ablation_rep.pdf",
                  s=s)

    # side-by-side panel
    plot_panel(traj_base, traj_rep, CFG["tau_vals"], CFG["T_vals"], CFG, s)

    # baseline heterogeneity ablation: fixed tau, vary eps_theta
    print("\nRunning baseline heterogeneity ablation ...")
    traj_het, eps_theta_vals = run_baseline_het(CFG)
    plot_baseline_het(traj_het, eps_theta_vals, CFG["T_vals"], s)

    # subspace distance plot: fixed tau=tau_for_het, over iterations
    print("\nRunning subspace distance experiment ...")
    traj_dist = run_subspace_dist(CFG)
    plot_subspace_dist(traj_dist, CFG["T_vals"], CFG["tau_for_het"], s)

    print("\n✓ All done.")


if __name__ == "__main__":
    main()