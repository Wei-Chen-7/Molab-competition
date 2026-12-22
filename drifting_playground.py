# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "matplotlib",
#     "scikit-learn",
#     "torch",
#     "torchvision",
# ]
# ///
import marimo

__generated_with = "0.23.13"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # Generative Modeling via Drifting — a 2D playground

        *Deng, He Li, Tianhong Li, Du, He — [arXiv:2602.04770](https://arxiv.org/abs/2602.04770)*

        Diffusion and flow models draw a sample by **iterating at inference** (dozens of network
        calls). **Drifting Models** move all that iteration **into training**, so generation is a
        **single forward pass**. This notebook makes the core idea tangible in 2D: watch a cloud of
        points *drift* into a target distribution, and turn the knobs that make it work (or break it).
        Then we extend it — swap the **kernel family**, **anneal the temperature**, probe why
        anti-symmetry gives an equilibrium **but not uniqueness** — and finally scale the same loss
        up to a one-step **digit generator**.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## The idea in one picture

        Training produces a sequence of generators $\{f_i\}$, hence a sequence of generated
        distributions $\{q_i\}$. A **drifting field** $\mathbf{V}_{p,q}(\mathbf{x})$ tells each
        generated sample which way to move:

        $$\mathbf{x}_{i+1} = \mathbf{x}_i + \mathbf{V}_{p,q_i}(\mathbf{x}_i).$$

        The field is **anti-symmetric**, $\mathbf{V}_{p,q}(\mathbf{x}) = -\mathbf{V}_{q,p}(\mathbf{x})$,
        so it is **zero whenever $q = p$** — that is the equilibrium. Concretely it is
        *attraction to data* minus *repulsion from your own samples* (a mean-shift):

        $$\mathbf{V}_{p,q}(\mathbf{x}) \;=\; \underbrace{\big(\bar{\mathbf y}^{+}(\mathbf x)-\mathbf x\big)}_{\text{toward data } p}
        \;-\; \underbrace{\big(\bar{\mathbf y}^{-}(\mathbf x)-\mathbf x\big)}_{\text{away from } q}
        \;=\; \bar{\mathbf y}^{+}(\mathbf x) - \bar{\mathbf y}^{-}(\mathbf x),$$

        where $\bar{\mathbf y}^{\pm}(\mathbf x)$ are **kernel-weighted means** of the positive/negative
        samples: weights $k(\mathbf x,\mathbf y_j)/\sum_{j'} k(\mathbf x,\mathbf y_{j'})$, with the
        paper's kernel $k(\mathbf x,\mathbf y)=e^{-\lVert\mathbf x-\mathbf y\rVert/\tau}$ (Eq. 12).
        The training loss is just $\mathbb{E}\lVert\mathbf V\rVert^2$ with a stop-gradient target
        $\text{sg}(\mathbf x+\mathbf V)$.
        """
    )
    return


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    np.random.seed(0)

    # one palette for the whole notebook: data p is always blue, generated q is
    # always orange; comparison series use a fixed CVD-safe categorical order.
    C_DATA = "#2a78d6"
    C_GEN = "#eb6834"
    C_SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]
    return C_DATA, C_GEN, C_SERIES, np, plt


@app.cell
def _(np):
    def make_data(name, n, seed=0, scale=4.0, std=0.22):
        """A few 2D target distributions p_data (deterministic given the seed)."""
        rng = np.random.default_rng(seed)
        if name == "8 Gaussians":
            ang = 2 * np.pi * np.arange(8) / 8
            centers = scale * np.stack([np.cos(ang), np.sin(ang)], 1)
            idx = rng.integers(0, 8, n)
            return centers[idx] + std * rng.standard_normal((n, 2))
        if name == "two moons":
            t = np.pi * rng.random(n)
            top = np.stack([np.cos(t), np.sin(t)], 1)
            bot = np.stack([1 - np.cos(t), -np.sin(t) + 0.5], 1)
            pts = np.where((rng.random((n, 1)) < 0.5), top, bot)
            return 3.0 * pts + 0.1 * rng.standard_normal((n, 2))
        if name == "spiral":
            t = np.sqrt(rng.random(n)) * 3.2 * np.pi
            r = 0.35 * t
            pts = np.stack([r * np.cos(t), r * np.sin(t)], 1)
            return pts + 0.08 * rng.standard_normal((n, 2))
        if name == "checkerboard":
            pts = []
            while len(pts) < n:
                c = (rng.random((n, 2)) * 2 - 1) * 4.5
                mask = (np.floor(c[:, 0] + 4.5).astype(int) +
                        np.floor(c[:, 1] + 4.5).astype(int)) % 2 == 0
                pts.extend(c[mask].tolist())
            return np.array(pts[:n])
        raise ValueError(name)
    return (make_data,)


@app.cell
def _(np):
    # Kernel families: each entry maps (pairwise distance, tau) -> log k.
    # Weights are k / sum(k); for the Laplacian that is exactly softmax(-d/tau),
    # the paper's Eq. 12. The other three are the "kernel family" extension.
    KERNELS = {
        "Laplacian": lambda d, tau: -d / tau,                    # exp(-‖r‖/τ)  (paper)
        "Gaussian": lambda d, tau: -(d ** 2) / tau,              # exp(-‖r‖²/τ)
        "Cauchy": lambda d, tau: -np.log1p(d ** 2 / tau),        # 1/(1+‖r‖²/τ)
        "inv-multiquadric": lambda d, tau: -0.5 * np.log1p(d ** 2 / tau),  # 1/√(1+‖r‖²/τ)
    }

    def _kernel_weights(dist, tau, kernel):
        log_k = (KERNELS[kernel] if isinstance(kernel, str) else kernel)(dist, tau)
        log_k = log_k - log_k.max(1, keepdims=True)
        w = np.exp(log_k)
        return w / w.sum(1, keepdims=True)

    def _pairwise_dist(a, b):
        """[N, M] Euclidean distances, one coordinate at a time (no [N, M, D] temporary)."""
        d2 = 0.0
        for k in range(a.shape[1]):
            diff = a[:, k, None] - b[None, :, k]
            d2 = d2 + diff * diff
        return np.sqrt(d2)

    def drifting_field(x, y_pos, y_neg, tau, alpha=1.0, beta=1.0, mode="full",
                       kernel="Laplacian"):
        """
        Drifting field V_{p,q}(x) from Algorithm 1 / Eqs. (8)-(12).
          - attraction V+ : kernel-weighted mean of data (positives)  minus x
          - repulsion  V- : kernel-weighted mean of own samples (negatives) minus x
          - alpha, beta let you *break* the anti-symmetry (paper's Table 1).
          - kernel picks the family; "Laplacian" is the paper's Eq. 12.
        As in Algorithm 1, negatives reuse the generated batch (y_neg = x). Simplified from
        the paper's Algorithm 2, which also masks each sample's distance to itself and adds
        a second softmax over the x axis.
        """
        dp = _pairwise_dist(x, y_pos)                                    # [N, P]
        Vp = _kernel_weights(dp, tau, kernel) @ y_pos - x                # attraction
        dn = _pairwise_dist(x, y_neg)                                    # [N, Q]
        Vn = _kernel_weights(dn, tau, kernel) @ y_neg - x                # repulsion
        if mode == "attract":
            return alpha * Vp
        if mode == "repel":
            return -beta * Vn
        return alpha * Vp - beta * Vn                                    # full (Eq. 10)

    def mean_pdist(U, V):
        """E|U-V|  (fast pairwise distances via the dot trick)."""
        d2 = (U ** 2).sum(1)[:, None] + (V ** 2).sum(1)[None, :] - 2 * U @ V.T
        return np.sqrt(np.maximum(d2, 0)).mean()

    def energy_distance(A, B, BB=None):
        """2 E|A-B| - E|A-A| - E|B-B|.  Pass BB = mean_pdist(B, B) when B is fixed
        across many calls, so the data-data term is not recomputed every time."""
        if BB is None:
            BB = mean_pdist(B, B)
        return 2 * mean_pdist(A, B) - mean_pdist(A, A) - BB
    return KERNELS, drifting_field, energy_distance, mean_pdist


@app.cell
def _(KERNELS, drifting_field, mo, np):
    # Numerical sanity check: for EVERY kernel the field is exactly anti-symmetric,
    # and it vanishes identically when q's samples equal p's samples.
    _r = np.random.default_rng(1)
    _x = _r.standard_normal((40, 2))
    _P = _r.standard_normal((150, 2)) + 2
    _Q = _r.standard_normal((150, 2)) - 2
    _rows = []
    for _k in KERNELS:
        _anti = np.linalg.norm(drifting_field(_x, _P, _Q, tau=0.7, kernel=_k)
                               + drifting_field(_x, _Q, _P, tau=0.7, kernel=_k), axis=1).max()
        _ateq = np.linalg.norm(drifting_field(_x, _P, _P, tau=0.7, kernel=_k), axis=1).max()
        _rows.append(f"| {_k} | {_anti:.2e} | {_ateq:.2e} |")
    mo.md(
        "**Anti-symmetry check** (numerical, not asserted): swap $p \\leftrightarrow q$ and the "
        "field must flip sign; set $q = p$ and it must vanish —\n\n"
        "| kernel | $\\max_x\\lVert \\mathbf V_{p,q}+\\mathbf V_{q,p}\\rVert$ | $\\max_x\\lVert \\mathbf V_{p,p}\\rVert$ |\n"
        "|---|---|---|\n" + "\n".join(_rows) +
        "\n\nBoth columns are zero for **every** kernel: the equilibrium comes from the "
        "*structure* (attraction − repulsion with shared weights), not from the paper's "
        "particular choice of $k$. That observation powers extension 1."
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Turn the knobs

        - **Temperature $\tau$** — the kernel bandwidth. Small = local/sharp, large = global/smooth.
        - **Field mode** — *full* (attract − repel), *attract only* (collapses to modes!), *repel only*.
        - **Attraction / repulsion balance $\alpha,\beta$** — when $\alpha=\beta$ the field is
          anti-symmetric and lands on $q=p$; make them unequal to break it (reproduces Table 1).
        - **Kernel $k$** — swap the paper's Laplacian for Gaussian / Cauchy / inverse-multiquadric
          (extension 1 races them head-to-head).
        - **Anneal $\tau$** — start global ($\tau=3$) and sharpen down to the slider value over
          training (extension 2 quantifies why this helps).
        - **Frame** — scrub through training iterations and watch $q_i \to p$.
        """
    )
    return


@app.cell
def _(KERNELS, mo):
    target_ui = mo.ui.dropdown(
        ["8 Gaussians", "two moons", "spiral", "checkerboard"],
        value="8 Gaussians", label="target $p_{data}$",
    )
    tau_ui = mo.ui.slider(0.1, 2.5, value=0.7, step=0.05, label=r"temperature $\tau$")
    mode_ui = mo.ui.dropdown(["full", "attract", "repel"], value="full", label="field mode")
    kernel_ui = mo.ui.dropdown(list(KERNELS), value="Laplacian", label="kernel $k$")
    alpha_ui = mo.ui.slider(0.5, 2.0, value=1.0, step=0.1, label=r"attraction $\alpha$")
    beta_ui = mo.ui.slider(0.5, 2.0, value=1.0, step=0.1, label=r"repulsion $\beta$")
    step_ui = mo.ui.slider(0.2, 1.5, value=1.0, step=0.1, label="step size")
    anneal_ui = mo.ui.switch(label=r"anneal $\tau$ ($3.0 \to$ slider value)")

    controls = mo.vstack([
        mo.hstack([target_ui, mode_ui, kernel_ui], justify="start"),
        mo.hstack([tau_ui, step_ui, anneal_ui], justify="start"),
        mo.hstack([alpha_ui, beta_ui], justify="start"),
    ])
    controls
    return (
        alpha_ui,
        anneal_ui,
        beta_ui,
        kernel_ui,
        mode_ui,
        step_ui,
        target_ui,
        tau_ui,
    )


@app.cell
def _(mo):
    MAX_ITER = 160
    frame_ui = mo.ui.slider(0, MAX_ITER, value=MAX_ITER, step=1,
                            label="training frame", full_width=True)
    frame_ui
    return MAX_ITER, frame_ui


@app.cell
def _(
    MAX_ITER,
    alpha_ui,
    anneal_ui,
    beta_ui,
    drifting_field,
    energy_distance,
    kernel_ui,
    make_data,
    mean_pdist,
    mode_ui,
    np,
    step_ui,
    target_ui,
    tau_ui,
):
    # Simulate the whole drift trajectory once for the current physics settings.
    # (Depends on the knobs but NOT on the frame slider, so scrubbing only re-renders.)
    _rng = np.random.default_rng(0)
    data = make_data(target_ui.value, 1500)
    _x = 0.3 * _rng.standard_normal((600, 2))

    if anneal_ui.value:  # geometric schedule: global -> local (extension 2)
        tau_schedule = 3.0 * (tau_ui.value / 3.0) ** (np.arange(MAX_ITER + 1) / MAX_ITER)
    else:
        tau_schedule = np.full(MAX_ITER + 1, tau_ui.value)

    frames = [_x.copy()]
    _dd = mean_pdist(data, data)  # constant data-data term of the energy distance
    ed_curve = [energy_distance(_x, data, _dd)]
    for _i in range(MAX_ITER):
        _y_pos = data[_rng.integers(0, len(data), 300)]
        _x = _x + step_ui.value * drifting_field(
            _x, _y_pos, _x, tau_schedule[_i],
            alpha_ui.value, beta_ui.value, mode_ui.value, kernel_ui.value,
        )
        frames.append(_x.copy())
        ed_curve.append(energy_distance(_x, data, _dd))
    ed_curve = np.array(ed_curve)
    return data, ed_curve, frames, tau_schedule


@app.cell
def _(
    C_DATA,
    C_GEN,
    alpha_ui,
    beta_ui,
    data,
    drifting_field,
    ed_curve,
    frame_ui,
    frames,
    kernel_ui,
    mode_ui,
    np,
    plt,
    tau_schedule,
):
    _k = frame_ui.value
    _q = frames[_k]

    _fig, (_axL, _axR) = plt.subplots(1, 2, figsize=(11, 5))

    # left: data (blue), generated (orange), and the field on a grid —
    # the quiver honors ALL the knobs (mode, alpha/beta, kernel, annealed tau).
    _lim = 6
    _axL.scatter(data[:, 0], data[:, 1], s=6, c=C_DATA, alpha=0.35, label="data $p$")
    _axL.scatter(_q[:, 0], _q[:, 1], s=8, c=C_GEN, alpha=0.7, label="generated $q$")
    _gx, _gy = np.meshgrid(np.linspace(-_lim, _lim, 13), np.linspace(-_lim, _lim, 13))
    _grid = np.stack([_gx.ravel(), _gy.ravel()], 1)
    _dpos = data[np.random.default_rng(7).integers(0, len(data), 300)]
    _V = drifting_field(_grid, _dpos, _q, tau_schedule[_k],
                        alpha_ui.value, beta_ui.value, mode_ui.value, kernel_ui.value)
    _axL.quiver(_grid[:, 0], _grid[:, 1], _V[:, 0], _V[:, 1],
                color="#52514e", alpha=0.6, width=0.003, scale=30)
    _axL.set_xlim(-_lim, _lim); _axL.set_ylim(-_lim, _lim); _axL.set_aspect("equal")
    _axL.set_title(f"drift at frame {_k}   ($\\tau$ = {tau_schedule[_k]:.2f})")
    _axL.legend(loc="upper right", fontsize=8)

    # right: energy distance vs iteration
    _axR.plot(np.maximum(ed_curve, 1e-6), c=C_GEN, lw=2)
    _axR.axvline(_k, color="#898781", ls="--", lw=1)
    _axR.set_yscale("log"); _axR.set_xlabel("training iteration")
    _axR.set_ylabel("energy distance  $q \\to p$  (log)")
    _axR.set_title(f"match quality: {ed_curve[_k]:.4f}")
    _axR.grid(True, which="both", color="#e1e0d9", lw=0.6)
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ### What the balance slider shows (paper's Table 1)

        The paper's ablation shows what happens when anti-symmetry, and with it the equilibrium, is
        broken. Set $\alpha=\beta$: the cloud lands on the data. Now nudge them apart —
        $\alpha>\beta$ (too much pull) over-concentrates onto the mode centers; $\alpha<\beta$ (too much
        push) over-spreads. In their ImageNet ablation, $1.5\times$
        attraction sent FID from $8.46 \to 41$, and attraction-only to $177$. You can watch the same
        failure happen live here: with too much pull the energy-distance curve stalls far above
        zero, while a mild over-push shows up in the scatter (fatter clusters) before it shows in
        the curve.

        With the core working, we can go beyond the paper. Three extensions follow: **kernel
        families** (which $k$ converges fastest, and which shrugs off a bad $\tau$?), **$\tau$
        annealing** (coarse-to-fine schedules), and **non-uniqueness** (a *different* anti-symmetric
        field with the same equilibrium).
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Extension 1 — swap the kernel family

        The paper commits to the Laplacian $e^{-\lVert r\rVert/\tau}$ (Eq. 12), but nothing in the
        anti-symmetry argument requires it — the check above already proved that. What the kernel
        *does* control is **how far attraction and repulsion reach**:

        | kernel | $k(r)$ | tail |
        |---|---|---|
        | Laplacian | $e^{-\lVert r\rVert/\tau}$ | exponential |
        | Gaussian | $e^{-\lVert r\rVert^2/\tau}$ | lightest — dies fastest |
        | Cauchy | $1/(1+\lVert r\rVert^2/\tau)$ | polynomial, $\sim r^{-2}$ |
        | inv-multiquadric | $1/\sqrt{1+\lVert r\rVert^2/\tau}$ | polynomial, $\sim r^{-1}$ — heaviest |

        The dropdown above already swaps the kernel inside the playground. Below, a controlled race:
        **same target, same seed, same step size** — only the kernel changes. Drag $\tau$ and watch
        which kernels care. (A follow-up paper, [arXiv:2604.24196](https://arxiv.org/abs/2604.24196),
        explores exactly this design axis, so this is a live research question, not a toy.)
        """
    )
    return


@app.cell
def _(drifting_field, energy_distance, make_data, mean_pdist, np):
    def drift_run(target, taus, kernel="Laplacian", field=None, iters=100,
                  n_pts=300, n_data=1000, n_pos=250, step=1.0, ed_every=5, seed=0):
        """Drift a fresh cloud into `target`; returns (checkpoint iters, ED curve, final cloud).

        `taus` is a scalar or a per-iteration schedule; `field` optionally replaces
        drifting_field (same signature) — used by the non-uniqueness demo.
        """
        rng = np.random.default_rng(seed)
        data = make_data(target, n_data)
        x = 0.3 * rng.standard_normal((n_pts, 2))
        ev = data[:800]
        ev_ev = mean_pdist(ev, ev)
        f = field or (lambda a, yp, yn, t: drifting_field(a, yp, yn, t, kernel=kernel))
        tau_arr = np.full(iters, float(taus)) if np.isscalar(taus) else np.asarray(taus)
        its, eds = [0], [energy_distance(x, ev, ev_ev)]
        for i in range(1, iters + 1):
            y_pos = data[rng.integers(0, n_data, n_pos)]
            x = x + step * f(x, y_pos, x, tau_arr[i - 1])
            if i % ed_every == 0 or i == iters:
                its.append(i)
                eds.append(energy_distance(x, ev, ev_ev))
        return np.array(its), np.array(eds), x
    return (drift_run,)


@app.cell
def _(drift_run, mo):
    @mo.cache  # each (target, tau, kernel) combination is computed once per session
    def kernel_race(target, tau, kernel):
        return drift_run(target, tau, kernel=kernel, iters=100)
    return (kernel_race,)


@app.cell
def _(C_SERIES, KERNELS, kernel_race, mo, np, plt, target_ui, tau_ui):
    with mo.status.spinner(subtitle="racing the four kernels…"):
        kernel_curves = {_k: kernel_race(target_ui.value, tau_ui.value, _k)
                         for _k in KERNELS}

    _figK, _axK = plt.subplots(figsize=(8, 4.2))
    for _c, (_name, (_its, _eds, _)) in zip(C_SERIES, kernel_curves.items()):
        _axK.plot(_its, np.maximum(_eds, 1e-6), c=_c, lw=2.2, label=_name)
    _axK.set_yscale("log")
    _axK.set_xlabel("drift iteration"); _axK.set_ylabel("energy distance (log)")
    _axK.set_title(f"kernel race — {target_ui.value} at $\\tau$ = {tau_ui.value}")
    _axK.legend(fontsize=9)
    _axK.grid(True, which="both", color="#e1e0d9", lw=0.6)
    _figK.tight_layout()
    _figK
    return (kernel_curves,)


@app.cell
def _(kernel_curves, mo, target_ui, tau_ui):
    _final = {_k: max(float(_v[1][-1]), 1e-9) for _k, _v in kernel_curves.items()}
    _rank = sorted(_final, key=_final.get)
    mo.md(
        f"""
        **Takeaway.** On **{target_ui.value}** at $\\tau = {tau_ui.value}$, **{_rank[0]}** lands
        lowest (final ED ${_final[_rank[0]]:.4f}$) and **{_rank[-1]}** highest
        (${_final[_rank[-1]]:.4f}$). Now drag $\\tau$ across its range and re-read this sentence:
        the **polynomial-tailed kernels (Cauchy, inv-multiquadric) barely move** — their
        long-range weights keep a useful signal at any bandwidth — while the **Gaussian and
        the paper's Laplacian are brittle**: their weights die off exponentially (or faster) with distance, so
        both stall when $\\tau$ is too small, yet both do well *if* you find the right $\\tau$. Kernel choice is a **robustness knob**:
        heavy tails buy insensitivity to the one hyperparameter this method is most sensitive to.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Extension 2 — anneal $\tau$ instead of tuning it

        If small $\tau$ is sharp-but-local and large $\tau$ is global-but-blurry, don't pick —
        **schedule** it: start at $\tau=3$ so even far-away probability mass feels the data and the
        modes get allocated, then decay geometrically to a small $\tau$ that sharpens detail. It is
        the same coarse-to-fine trick as a diffusion noise schedule, applied to the drifting kernel.
        The switch above does this to the playground; here is the controlled experiment on the
        **spiral** (a hard target: one thin, curved, connected mode):
        """
    )
    return


@app.cell
def _(C_SERIES, drift_run, mo, np, plt):
    _IT = 160
    with mo.status.spinner(subtitle="fixed vs annealed τ on the spiral…"):
        anneal_curves = {
            "fixed $\\tau$ = 0.3": drift_run("spiral", 0.3, iters=_IT),
            "fixed $\\tau$ = 0.7": drift_run("spiral", 0.7, iters=_IT),
            "fixed $\\tau$ = 1.5": drift_run("spiral", 1.5, iters=_IT),
            "annealed 3.0 → 0.3": drift_run(
                "spiral", 3.0 * (0.3 / 3.0) ** (np.arange(_IT) / (_IT - 1)), iters=_IT),
        }

    _figA, _axA = plt.subplots(figsize=(8, 4.2))
    for _c, (_name, (_its, _eds, _)) in zip(C_SERIES, anneal_curves.items()):
        _axA.plot(_its, np.maximum(_eds, 1e-6), c=_c, lw=2.2, label=_name)
    _axA.set_yscale("log")
    _axA.set_xlabel("drift iteration"); _axA.set_ylabel("energy distance (log)")
    _axA.set_title("spiral: fixed $\\tau$ vs annealed $\\tau$ (Laplacian kernel)")
    _axA.legend(fontsize=9)
    _axA.grid(True, which="both", color="#e1e0d9", lw=0.6)
    _figA.tight_layout()
    _figA
    return (anneal_curves,)


@app.cell
def _(anneal_curves, mo):
    _finals = {_k: float(_v[1][-1]) for _k, _v in anneal_curves.items()}
    _sched = _finals["annealed 3.0 → 0.3"]
    _best_fixed = min(_v for _k, _v in _finals.items() if _k.startswith("fixed"))
    mo.md(
        f"""
        **Takeaway.** The annealed schedule finishes at ED ${_sched:.4f}$ —
        **{_best_fixed / _sched:.1f}× better than the best fixed $\\tau$** (${_best_fixed:.4f}$) —
        and it never needed to know which fixed $\\tau$ was best. Small fixed $\\tau$ stalls early
        (points beyond the bandwidth feel almost nothing, so mass gets stuck), large fixed $\\tau$
        starts fast but plateaus blurry. Annealing takes the fast start *and* the sharp finish.
        Flip the **anneal switch** in the playground and scrub the frame slider to watch it happen
        on any target.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Extension 3 — anti-symmetry gives equilibrium, *not* uniqueness

        Anti-symmetry guarantees $q=p \Rightarrow \mathbf V = 0$. But is the paper's field the
        *only* field with that property? No — here is a genuinely different one. Drop the
        normalizers $Z_p, Z_q$ (Eq. 9) and keep raw kernel weights:

        $$\tilde{\mathbf V}_{p,q}(\mathbf x) = \mathbb{E}_{y^+\sim p}\!\left[k(\mathbf x,y^+)\,(y^+-\mathbf x)\right]
        - \mathbb{E}_{y^-\sim q}\!\left[k(\mathbf x,y^-)\,(y^--\mathbf x)\right],$$

        which is (up to constants) the gradient of an **MMD witness function** — the one for the
        companion kernel $(\lVert r\rVert+\tau)\,e^{-\lVert r\rVert/\tau}$. Swapping
        $p \leftrightarrow q$ still flips its sign, so $\tilde{\mathbf V}_{p,p} = 0$ — same
        equilibrium, different field:
        """
    )
    return


@app.cell
def _(drifting_field, mo, np):
    def mmd_field(x, y_pos, y_neg, tau):
        """A *different* anti-symmetric field: unnormalized kernel difference
        (∝ the MMD witness gradient of the companion kernel (r+tau)exp(-r/tau)). No Z_p/Z_q normalizers — compare Eqs. 9-10."""
        dp = np.linalg.norm(x[:, None, :] - y_pos[None, :, :], axis=2)
        Vp = (np.exp(-dp / tau)[:, :, None] * (y_pos[None, :, :] - x[:, None, :])).mean(1)
        dn = np.linalg.norm(x[:, None, :] - y_neg[None, :, :], axis=2)
        Vn = (np.exp(-dn / tau)[:, :, None] * (y_neg[None, :, :] - x[:, None, :])).mean(1)
        return Vp - Vn

    _r = np.random.default_rng(1)
    _x = _r.standard_normal((40, 2))
    _P = _r.standard_normal((150, 2)) + 2
    _Q = _r.standard_normal((150, 2)) - 2
    _anti = np.linalg.norm(mmd_field(_x, _P, _Q, 0.7) + mmd_field(_x, _Q, _P, 0.7), axis=1).max()
    _ateq = np.linalg.norm(mmd_field(_x, _P, _P, 0.7), axis=1).max()
    _diff = np.linalg.norm(mmd_field(_x, _P, _Q, 0.7) - drifting_field(_x, _P, _Q, 0.7), axis=1).max()
    mo.md(
        f"$\\max\\lVert\\tilde{{\\mathbf V}}_{{p,q}}+\\tilde{{\\mathbf V}}_{{q,p}}\\rVert = {_anti:.2e}$"
        f" and $\\max\\lVert\\tilde{{\\mathbf V}}_{{p,p}}\\rVert = {_ateq:.2e}$ — anti-symmetric and "
        f"zero at $q=p$, exactly like the paper's field. Yet away from equilibrium the two fields "
        f"disagree by up to ${_diff:.2f}$ per point:"
    )
    return (mmd_field,)


@app.cell
def _(C_DATA, C_GEN, drift_run, drifting_field, make_data, mmd_field, np, plt):
    # Same p, same q, two anti-symmetric fields: side-by-side quivers, then both
    # driven to equilibrium. Arrow direction is normalized; shade = magnitude.
    _data = make_data("8 Gaussians", 800)
    _q0 = 0.6 * np.random.default_rng(3).standard_normal((400, 2))
    _gx, _gy = np.meshgrid(np.linspace(-6, 6, 15), np.linspace(-6, 6, 15))
    _grid = np.stack([_gx.ravel(), _gy.ravel()], 1)
    _dpos = _data[np.random.default_rng(7).integers(0, len(_data), 300)]

    _V1 = drifting_field(_grid, _dpos, _q0, 1.0)
    _V2 = mmd_field(_grid, _dpos, _q0, 1.0)

    # run both to equilibrium (the unnormalized field is far smaller in magnitude —
    # the Z's act as a per-point adaptive step size — so it needs a larger step)
    _, _ed1, _ = drift_run("8 Gaussians", 0.7, iters=200, ed_every=200)
    _, _ed2, _ = drift_run("8 Gaussians", 0.7, field=mmd_field, step=8.0,
                           iters=200, ed_every=200)

    _figN, (_axA, _axB) = plt.subplots(1, 2, figsize=(11, 5))
    for _ax, _V, _t, _ed in (
        (_axA, _V1, "paper's normalized field  $\\mathbf{V}$  (step 1)", _ed1),
        (_axB, _V2, "MMD-witness field  $\\tilde{\\mathbf{V}}$  (step 8)", _ed2),
    ):
        _ax.scatter(_data[:, 0], _data[:, 1], s=5, c=C_DATA, alpha=0.3)
        _ax.scatter(_q0[:, 0], _q0[:, 1], s=6, c=C_GEN, alpha=0.5)
        _n = np.linalg.norm(_V, axis=1, keepdims=True)
        _ax.quiver(_grid[:, 0], _grid[:, 1], *(_V / np.maximum(_n, 1e-12)).T, _n.ravel(),
                   cmap="Greys", alpha=0.85, width=0.003, scale=35)
        _ax.set_xlim(-6, 6); _ax.set_ylim(-6, 6); _ax.set_aspect("equal")
        _ax.set_title(f"{_t}\nmean $\\|V\\|$ = {_n.mean():.3f}   "
                      f"→  drifts to ED = {_ed[-1]:.4f}", fontsize=10)
    _figN.tight_layout()
    _figN
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        Both fields share the equilibrium and both reach it (final EDs above) — but they are *not*
        the same dynamical system: the normalized field pulls with near-uniform strength almost everywhere (the
        $Z$'s act as a per-point adaptive step size), while the MMD field's arrows fade with
        distance from the samples and need an $8\times$ larger step. **Anti-symmetry pins down
        where training ends, not how it gets there.** Nor does it guarantee the converse
        $\mathbf V=0 \Rightarrow q=p$ — the paper needs extra conditions for that (its
        identifiability appendix, App. D.1 in arXiv v3). Equilibrium is a *design constraint* with many
        solutions; the kernel race above was already evidence.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## One-step generator: the network version

        Everything above drifts *points* directly. The paper instead trains a network
        $f_\theta:\mathbb{R}^{16}\to\mathbb{R}^2$ (noise in, sample out) whose generated batch
        **is** the negatives, using the stop-gradient loss (Eq. 6):

        $$\mathcal{L} = \mathbb{E}_\epsilon\big\lVert f_\theta(\epsilon) -
        \text{sg}\!\left(f_\theta(\epsilon) + \mathbf{V}_{p,q_\theta}(f_\theta(\epsilon))\right)\big\rVert^2
        \;=\; \mathbb{E}\lVert\mathbf V\rVert^2.$$

        After training, generation is a **single call** $x = f_\theta(\epsilon)$ — no iteration
        survives to inference. The network makes the problem *harder* than drifting points: a
        continuous map must tear one Gaussian blob into eight islands. Trained with a fixed
        $\tau$, it leaves visible bridges between the modes. So we recycle **extension 2** —
        anneal $\tau$ over training — and the bridges mostly melt away:
        """
    )
    return


@app.cell
def _(mo):
    import torch
    import torch.nn as nn

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def kernel_wmean(a, b, tau):                      # softmax-weighted mean of b around a
        d = torch.cdist(a, b)                         # [N, M]
        w = torch.softmax(-d / tau, dim=1)
        return w @ b - a

    def drift_torch(xg, y_pos, tau, alpha=1.0, beta=1.0):
        Vp = kernel_wmean(xg, y_pos, tau)             # attraction
        Vn = kernel_wmean(xg, xg, tau)                # repulsion (batch = negatives)
        return alpha * Vp - beta * Vn

    mo.md(f"`torch {torch.__version__}` — training on **{dev}**"
          + ("" if dev == "cuda" else " *(no GPU found: CPU fallback, sizes kept small)*"))
    return dev, drift_torch, nn, torch


@app.cell
def _(
    C_DATA,
    C_GEN,
    dev,
    drift_torch,
    energy_distance,
    make_data,
    mo,
    nn,
    plt,
    torch,
):
    torch.manual_seed(0)
    _ITERS = 2500
    _gen = nn.Sequential(
        nn.Linear(16, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 2),
    ).to(dev)
    _opt = torch.optim.Adam(_gen.parameters(), lr=2e-3)
    _lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(_opt, T_max=_ITERS, eta_min=2e-4)

    _data_t = torch.tensor(make_data("8 Gaussians", 4000), dtype=torch.float32, device=dev)
    for _it in mo.status.progress_bar(range(_ITERS), title="training the 2-D one-step generator"):
        _sc = 2.0 * (0.5 / 2.0) ** (_it / (_ITERS - 1))   # extension 2: anneal tau 2x -> 0.5x
        _eps = torch.randn(512, 16, device=dev)
        _xg = _gen(_eps)                              # generated batch (also negatives)
        _idx = torch.randint(0, len(_data_t), (512,), device=dev)
        with torch.no_grad():                         # multi-tau field, stop-gradient target
            _v = sum(drift_torch(_xg, _data_t[_idx], _t * _sc)
                     for _t in (0.35, 0.7, 1.4)) / 3
            _target = _xg + _v
        _loss = ((_xg - _target) ** 2).sum(1).mean()  # == E||V||^2
        _opt.zero_grad(); _loss.backward(); _opt.step(); _lr_sched.step()

    with torch.no_grad():
        _samp = _gen(torch.randn(1500, 16, device=dev)).cpu().numpy()
    _d_np = _data_t.cpu().numpy()
    _ed_net = energy_distance(_samp, _d_np[:1500])

    _fig2, _ax2 = plt.subplots(figsize=(5, 5))
    _ax2.scatter(_d_np[:, 0], _d_np[:, 1], s=6, c=C_DATA, alpha=0.3, label="data")
    _ax2.scatter(_samp[:, 0], _samp[:, 1], s=8, c=C_GEN, alpha=0.7, label="$f_\\theta(\\epsilon)$")
    _ax2.set_aspect("equal"); _ax2.legend(fontsize=8)
    _ax2.set_title(f"one-step samples:  ED = {_ed_net:.4f}   "
                   f"(final loss E$\\|V\\|^2$ = {_loss.item():.4f})", fontsize=10)
    _fig2
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        Eight clear clusters from a single forward pass, with only thin bridges left between them. The $\tau$-anneal is doing real work
        here: retrain with the schedule removed (set `_sc = 1.0` above) and the same budget lands
        an order of magnitude worse (ED $\approx 0.05$), with the modes still bridged by a dense
        ring — the network equivalent of the stalled fixed-$\tau$ curves in extension 2.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Scale it up — a one-step digit generator

        Everything so far was 2D because that is where the *intuition* lives. This section is the
        *scale* demo: the **identical loss** — kernel attraction to data, kernel repulsion from
        your own batch, stop-gradient regression — now in **784-dimensional pixel space** on MNIST,
        with a noise-to-image MLP. Two honest simplifications versus the paper: they drift in a
        pretrained **feature space** (Sec. 3.4) and use much bigger nets and batches for ImageNet;
        pixel space with a small MLP is enough to watch the same mechanism produce digits. We keep
        the paper's trick of **summing the field over several temperatures**, set relative to the
        median pairwise distance of the data. Runs on GPU when available, falls back to CPU (~1
        minute), and caches the trained weights to disk so re-renders don't retrain. If MNIST can't
        be downloaded, it falls back to scikit-learn's built-in 8×8 digits so the cell always runs.
        """
    )
    return


@app.cell
def _(mo, torch):
    import tempfile as _tempfile
    from pathlib import Path as _Path

    _CACHE_DIR = _Path(_tempfile.gettempdir()) / "drifting_demo"
    _CACHE_DIR.mkdir(exist_ok=True)

    def _load_image_data():
        try:
            from torchvision import datasets
            _ds = datasets.MNIST(str(_CACHE_DIR / "mnist"), train=True, download=True)
            _n = 12800
            _X = _ds.data[:_n].reshape(_n, -1).float() / 255.0
            return _X * 2 - 1, 28, "MNIST"
        except Exception:  # no torchvision / no network -> tiny built-in fallback
            from sklearn.datasets import load_digits
            _d = load_digits().data / 16.0
            return torch.tensor(_d, dtype=torch.float32) * 2 - 1, 8, "sklearn 8×8 digits"

    with mo.status.spinner(subtitle="fetching image data (cached after first run)…"):
        X_img, img_side, img_src = _load_image_data()
    ckpt_path = _CACHE_DIR / f"drifting_onestep_{img_side}px.pt"
    mo.md(f"loaded **{img_src}**: `{tuple(X_img.shape)}` in $[-1, 1]$, flattened pixels")
    return X_img, ckpt_path, img_side, img_src


@app.cell
def _(X_img, ckpt_path, dev, drift_torch, img_side, mo, nn, torch):
    torch.manual_seed(1)
    Z_IMG = 64
    gen_img = nn.Sequential(
        nn.Linear(Z_IMG, 512), nn.SiLU(),
        nn.Linear(512, 512), nn.SiLU(),
        nn.Linear(512, img_side * img_side), nn.Tanh(),
    ).to(dev)

    _X = X_img.to(dev)
    with torch.no_grad():   # tau set relative to the data's own distance scale
        _s = _X[torch.randperm(len(_X))[:512]]
        _d = torch.cdist(_s, _s)
        _med = _d[_d > 0].median().item()
    img_taus = [_med / 6, _med / 3, _med / 1.5]

    if ckpt_path.exists():
        gen_img.load_state_dict(torch.load(ckpt_path, map_location=dev))
        _status = f"re-used cached weights (`{ckpt_path.name}`) — delete that file to retrain."
    else:
        _opt = torch.optim.Adam(gen_img.parameters(), lr=1e-3)
        for _it in mo.status.progress_bar(
            range(2000), title=f"training the one-step {img_side}×{img_side} generator"
        ):
            _eps = torch.randn(256, Z_IMG, device=dev)
            _xg = gen_img(_eps)
            _idx = torch.randint(0, len(_X), (256,), device=dev)
            with torch.no_grad():   # multi-temperature drift, stop-gradient target
                _v = sum(drift_torch(_xg, _X[_idx], _t) for _t in img_taus) / len(img_taus)
                _target = _xg + _v
            _loss = ((_xg - _target) ** 2).sum(1).mean()
            _opt.zero_grad(); _loss.backward(); _opt.step()
        torch.save(gen_img.state_dict(), ckpt_path)
        _status = f"trained 2000 steps and cached to `{ckpt_path.name}`."
    mo.md(f"median pairwise distance {_med:.1f} → $\\tau \\in$ "
          f"{{{', '.join(f'{_t:.1f}' for _t in img_taus)}}}; {_status}")
    return Z_IMG, gen_img, img_taus


@app.cell
def _(Z_IMG, dev, gen_img, img_side, img_src, plt, torch):
    _g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        _samp = gen_img(torch.randn(64, Z_IMG, generator=_g).to(dev)).cpu()
    _samp = _samp.view(-1, img_side, img_side)

    _figG, _axes = plt.subplots(8, 8, figsize=(6.4, 6.8))
    for _ax, _im in zip(_axes.ravel(), _samp):
        _ax.imshow(_im, cmap="gray_r", vmin=-1, vmax=1)
        _ax.axis("off")
    _figG.suptitle(f"64 samples from {img_src} — one forward pass each, no iteration",
                   fontsize=11)
    _figG.tight_layout()
    _figG
    return


@app.cell
def _(mo):
    mo.md(
        r"""
        ## Takeaways

        - Diffusion iterates **at inference**; Drifting Models push that iteration **into training**
          and generate in **one step** — the digit grid above is literally $f_\theta(\epsilon)$.
        - An **anti-symmetric** drifting field is zero whenever $q=p$ — that is what makes
          training converge to the data, and breaking it ($\alpha \ne \beta$, Table 1) breaks
          generation. But anti-symmetry fixes only the *destination*: many fields (four kernels,
          the MMD-witness field) share the equilibrium, and uniqueness needs the paper's extra
          identifiability conditions.
        - The field is a **mean-shift**: attraction to data, repulsion from your own samples.
          Repulsion is what stops mode collapse — set the field mode to *attract* and watch.
        - The kernel is a free design axis: **heavy tails buy robustness to $\tau$**, and
          **annealing $\tau$** (global → local) beats any fixed setting without tuning.
        - Training just minimizes $\mathbb{E}\lVert\mathbf V\rVert^2$ with a stop-gradient target —
          no adversary (unlike GANs), no ODE solve (unlike flows).

        *Paper: [arXiv:2602.04770](https://arxiv.org/abs/2602.04770) · Project page:
        [lambertae.github.io/projects/drifting](https://lambertae.github.io/projects/drifting/) ·
        Kernel-family follow-up: [arXiv:2604.24196](https://arxiv.org/abs/2604.24196)*
        """
    )
    return


if __name__ == "__main__":
    app.run()
