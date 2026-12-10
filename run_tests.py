import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import least_squares

# Default 5 sensors on the [0, 1] x [0, 1] unit square
DEFAULT_SENSORS = [
    (0.25, 0.25),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.75, 0.75),
    (0.50, 0.50),
]

PRIOR_MEAN = np.array([0.50, 0.50, np.log(5.0), np.log(0.10)], dtype=float)
PRIOR_STD = np.array([0.35, 0.35, 0.70, 0.70], dtype=float)
BOUNDS_LO = np.array([0.05, 0.05, -5.0, -6.0])
BOUNDS_HI = np.array([0.95, 0.95, 5.0, 2.0])


class HeatSolver2D:
    """2D heat equation solver using implicit Backward Euler on [0, 1]^2."""

    def __init__(self, nx=25, ny=25, t_end=1.0, n_steps=20):
        self.nx = nx
        self.ny = ny
        self.t_end = t_end
        self.n_steps = n_steps

        self.dx = 1.0 / (nx - 1)
        self.dy = 1.0 / (ny - 1)
        self.dt = t_end / n_steps

        self.x = np.linspace(0.0, 1.0, nx)
        self.y = np.linspace(0.0, 1.0, ny)
        self._lap = self._make_laplacian()

    def _make_laplacian(self):
        mx, my = self.nx - 2, self.ny - 2
        n_int = mx * my
        inv_dx2 = 1.0 / (self.dx ** 2)
        inv_dy2 = 1.0 / (self.dy ** 2)

        lap = sparse.lil_matrix((n_int, n_int), dtype=float)
        for iy in range(my):
            for ix in range(mx):
                row = iy * mx + ix
                lap[row, row] = -2.0 * (inv_dx2 + inv_dy2)
                if ix > 0:
                    lap[row, row - 1] = inv_dx2
                if ix < mx - 1:
                    lap[row, row + 1] = inv_dx2
                if iy > 0:
                    lap[row, row - mx] = inv_dy2
                if iy < my - 1:
                    lap[row, row + mx] = inv_dy2
        return lap.tocsc()

    def source_term(self, sources, width=0.08):
        """Sum one or more Gaussian heat sources [(x_s, y_s, Q), ...]."""
        X, Y = np.meshgrid(self.x, self.y)
        total_field = np.zeros_like(X, dtype=float)
        for x_s, y_s, Q in sources:
            r2 = (X - x_s) ** 2 + (Y - y_s) ** 2
            blob = np.exp(-0.5 * r2 / (width ** 2))
            area = np.trapezoid(np.trapezoid(blob, self.x, axis=1), self.y, axis=0)
            total_field += Q * blob / max(float(area), 1e-12)
        return total_field

    def simulate(self, kappa, sources, width=0.08):
        mx, my = self.nx - 2, self.ny - 2
        n_int = mx * my
        eye = sparse.eye(n_int, format="csc", dtype=float)
        mat = (eye - self.dt * kappa * self._lap).tocsc()

        rhs_step = self.dt * self.source_term(sources, width=width)[1:-1, 1:-1].ravel()
        history = np.zeros((self.n_steps + 1, self.ny, self.nx), dtype=float)
        u_int = np.zeros(n_int, dtype=float)

        for step in range(1, self.n_steps + 1):
            u_int = spsolve(mat, u_int + rhs_step)
            grid = np.zeros((self.ny, self.nx), dtype=float)
            grid[1:-1, 1:-1] = u_int.reshape((my, mx))
            history[step] = grid

        return history

    def _interp_point(self, field, sx, sy):
        fx = np.clip((sx - self.x[0]) / self.dx, 0.0, self.nx - 1.000001)
        fy = np.clip((sy - self.y[0]) / self.dy, 0.0, self.ny - 1.000001)
        ix, iy = int(np.floor(fx)), int(np.floor(fy))
        tx, ty = fx - ix, fy - iy

        top = (1.0 - tx) * field[iy, ix] + tx * field[iy, ix + 1]
        bot = (1.0 - tx) * field[iy + 1, ix] + tx * field[iy + 1, ix + 1]
        return float((1.0 - ty) * top + ty * bot)

    def predict_sensors(self, kappa, sources, sensor_coords=DEFAULT_SENSORS, width=0.08, sample_steps=None):
        history = self.simulate(kappa=kappa, sources=sources, width=width)
        steps = [self.n_steps // 2, self.n_steps] if sample_steps is None else sample_steps
        vals = [
            self._interp_point(history[t_idx], sx, sy)
            for t_idx in steps
            for sx, sy in sensor_coords
        ]
        return np.array(vals, dtype=float)


def unpack_single(u):
    x_s = float(np.clip(u[0], 0.05, 0.95))
    y_s = float(np.clip(u[1], 0.05, 0.95))
    Q = float(np.exp(np.clip(u[2], -5.0, 5.0)))
    kappa = float(np.exp(np.clip(u[3], -6.0, 2.0)))
    return x_s, y_s, Q, kappa


def fit_single_tikhonov(y_obs, solver, reg_lambda=0.05, sample_steps=None):
    steps = [solver.n_steps // 2, solver.n_steps] if sample_steps is None else sample_steps

    def residuals(u):
        x_s, y_s, Q, kappa = unpack_single(u)
        pred = solver.predict_sensors(
            kappa=kappa, sources=[(x_s, y_s, Q)], sample_steps=steps
        )
        data_err = pred - y_obs
        pen = np.sqrt(reg_lambda) * ((u - PRIOR_MEAN) / PRIOR_STD)
        return np.concatenate([data_err, pen])

    res = least_squares(residuals, x0=PRIOR_MEAN.copy(), bounds=(BOUNDS_LO, BOUNDS_HI))
    x_s, y_s, Q, kappa = unpack_single(res.x)
    pred = solver.predict_sensors(kappa=kappa, sources=[(x_s, y_s, Q)], sample_steps=steps)
    return {
        "x_s": x_s,
        "y_s": y_s,
        "Q": Q,
        "kappa": kappa,
        "u_opt": res.x,
        "rmse": float(np.sqrt(np.mean((pred - y_obs) ** 2))),
    }


def log_posterior_single(u, y_obs, solver, assumed_noise_std, sample_steps):
    x_s, y_s, Q, kappa = unpack_single(u)
    if not (0.05 < x_s < 0.95 and 0.05 < y_s < 0.95):
        return -np.inf

    pred = solver.predict_sensors(kappa=kappa, sources=[(x_s, y_s, Q)], sample_steps=sample_steps)
    ll = -0.5 * np.sum(((y_obs - pred) / assumed_noise_std) ** 2)
    lp = -0.5 * np.sum(((u - PRIOR_MEAN) / PRIOR_STD) ** 2)
    return float(ll + lp)


def sample_single_mcmc(
    y_obs,
    solver,
    assumed_noise_std,
    sample_steps,
    u_init,
    step_scale,
    n_draws=900,
    burn_in=300,
    seed=42,
):
    rng = np.random.default_rng(seed)
    u_curr = u_init.copy()
    lp_curr = log_posterior_single(u_curr, y_obs, solver, assumed_noise_std, sample_steps)

    total = burn_in + n_draws
    chain = np.empty((total, 4), dtype=float)
    accepted = 0

    for i in range(total):
        u_prop = u_curr + rng.normal(0.0, step_scale)
        lp_prop = log_posterior_single(u_prop, y_obs, solver, assumed_noise_std, sample_steps)
        if np.log(rng.uniform()) < (lp_prop - lp_curr):
            u_curr = u_prop
            lp_curr = lp_prop
            accepted += 1
        chain[i] = u_curr

    samples = np.array([unpack_single(u) for u in chain[burn_in:]])
    return {
        "x_s": samples[:, 0],
        "y_s": samples[:, 1],
        "Q": samples[:, 2],
        "kappa": samples[:, 3],
        "acc_rate": accepted / total,
    }


def unpack_two_sources(u):
    x1 = float(np.clip(u[0], 0.05, 0.95))
    y1 = float(np.clip(u[1], 0.05, 0.95))
    Q1 = float(np.exp(np.clip(u[2], -5.0, 5.0)))
    x2 = float(np.clip(u[3], 0.05, 0.95))
    y2 = float(np.clip(u[4], 0.05, 0.95))
    Q2 = float(np.exp(np.clip(u[5], -5.0, 5.0)))
    kappa = float(np.exp(np.clip(u[6], -6.0, 2.0)))
    return x1, y1, Q1, x2, y2, Q2, kappa


def fit_two_sources_tikhonov(y_obs, solver, reg_lambda=0.02, sample_steps=None):
    steps = [solver.n_steps // 2, solver.n_steps] if sample_steps is None else sample_steps
    p_mean = np.array([0.35, 0.65, np.log(4.0), 0.65, 0.35, np.log(4.0), np.log(0.10)])
    p_std = np.array([0.35, 0.35, 0.70, 0.35, 0.35, 0.70, 0.70])
    lo = np.array([0.05, 0.05, -5.0, 0.05, 0.05, -5.0, -6.0])
    hi = np.array([0.95, 0.95, 5.0, 0.95, 0.95, 5.0, 2.0])

    def residuals(u):
        x1, y1, Q1, x2, y2, Q2, kappa = unpack_two_sources(u)
        pred = solver.predict_sensors(
            kappa=kappa, sources=[(x1, y1, Q1), (x2, y2, Q2)], sample_steps=steps
        )
        data_err = pred - y_obs
        pen = np.sqrt(reg_lambda) * ((u - p_mean) / p_std)
        return np.concatenate([data_err, pen])

    res = least_squares(residuals, x0=p_mean.copy(), bounds=(lo, hi))
    x1, y1, Q1, x2, y2, Q2, kappa = unpack_two_sources(res.x)
    pred = solver.predict_sensors(
        kappa=kappa, sources=[(x1, y1, Q1), (x2, y2, Q2)], sample_steps=steps
    )
    return {
        "sources": [(x1, y1, Q1), (x2, y2, Q2)],
        "kappa": kappa,
        "rmse": float(np.sqrt(np.mean((pred - y_obs) ** 2))),
    }


def experiment_discretization():
    print("=" * 64)
    print("EXPERIMENT 1: Discretization Mismatch vs. Matching Grid")
    print("=" * 64)
    truth = {"x_s": 0.62, "y_s": 0.38, "Q": 6.0, "kappa": 0.08}
    noise_std = 0.015

    rng = np.random.default_rng(7)
    fine_solver = HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40)
    fine_steps = [10, 20, 30, 40]
    clean = fine_solver.predict_sensors(
        kappa=truth["kappa"],
        sources=[(truth["x_s"], truth["y_s"], truth["Q"])],
        sample_steps=fine_steps,
    )
    y_obs = clean + rng.normal(0.0, noise_std, size=clean.shape)

    configs = [
        ("Mismatched (21x21, 20 steps)", HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20), [5, 10, 15, 20]),
        ("Matched    (41x41, 40 steps)", HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40), [10, 20, 30, 40]),
    ]

    results = {}
    for label, solver, steps in configs:
        fit = fit_single_tikhonov(y_obs, solver, reg_lambda=0.05, sample_steps=steps)
        post = sample_single_mcmc(
            y_obs,
            solver,
            assumed_noise_std=noise_std,
            sample_steps=steps,
            u_init=fit["u_opt"],
            step_scale=np.array([0.0003, 0.0003, 0.0015, 0.0015]),
            n_draws=800,
            burn_in=250,
            seed=11,
        )
        results[label] = (fit, post)
        print(f"\n{label} | Tik RMSE={fit['rmse']:.5f} | MCMC acc={post['acc_rate']:.1%}")
        for k in ["x_s", "y_s", "Q", "kappa"]:
            lo, hi = np.percentile(post[k], [5.0, 95.0])
            print(f"  {k:5s}: truth={truth[k]:7.4f} | tik={fit[k]:7.4f} | 90% CI=[{lo:7.4f}, {hi:7.4f}]")

    return truth, results


def experiment_two_sources():
    print("\n" + "=" * 64)
    print("EXPERIMENT 2: Two Heat Sources (1-Source vs. 2-Source Fit)")
    print("=" * 64)
    true_sources = [(0.30, 0.70, 4.0), (0.72, 0.32, 5.0)]
    true_kappa = 0.08
    noise_std = 0.015

    rng = np.random.default_rng(19)
    fine_solver = HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40)
    clean = fine_solver.predict_sensors(
        kappa=true_kappa, sources=true_sources, sample_steps=[10, 20, 30, 40]
    )
    y_obs = clean + rng.normal(0.0, noise_std, size=clean.shape)

    inv_solver = HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20)
    steps = [5, 10, 15, 20]

    fit_1 = fit_single_tikhonov(y_obs, inv_solver, reg_lambda=0.02, sample_steps=steps)
    fit_2 = fit_two_sources_tikhonov(y_obs, inv_solver, reg_lambda=0.02, sample_steps=steps)

    print(f"True sources: {true_sources}, kappa={true_kappa:.4f} (noise_std={noise_std:.4f})")
    print(
        f"1-source fit: ({fit_1['x_s']:.3f}, {fit_1['y_s']:.3f}, Q={fit_1['Q']:.2f}), "
        f"kappa={fit_1['kappa']:.4f} | Sensor RMSE={fit_1['rmse']:.5f}"
    )
    s1, s2 = fit_2["sources"]
    print(
        f"2-source fit: ({s1[0]:.3f}, {s1[1]:.3f}, Q={s1[2]:.2f}) & "
        f"({s2[0]:.3f}, {s2[1]:.3f}, Q={s2[2]:.2f}), kappa={fit_2['kappa']:.4f} | Sensor RMSE={fit_2['rmse']:.5f}"
    )
    return true_sources, fit_1, fit_2


def experiment_misspecified_noise():
    print("\n" + "=" * 64)
    print("EXPERIMENT 3: Misspecified Noise Scale in Likelihood")
    print("=" * 64)
    truth = {"x_s": 0.62, "y_s": 0.38, "Q": 6.0, "kappa": 0.08}
    true_noise = 0.04

    rng = np.random.default_rng(23)
    fine_solver = HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40)
    clean = fine_solver.predict_sensors(
        kappa=truth["kappa"],
        sources=[(truth["x_s"], truth["y_s"], truth["Q"])],
        sample_steps=[10, 20, 30, 40],
    )
    y_obs = clean + rng.normal(0.0, true_noise, size=clean.shape)

    inv_solver = HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20)
    steps = [5, 10, 15, 20]
    fit = fit_single_tikhonov(y_obs, inv_solver, reg_lambda=0.05, sample_steps=steps)

    noise_cases = [
        ("Underestimated (sigma=0.01)", 0.01, np.array([0.00025, 0.00025, 0.0012, 0.0012])),
        ("Well-specified (sigma=0.04)", 0.04, np.array([0.0010, 0.0010, 0.0050, 0.0050])),
        ("Overestimated  (sigma=0.12)", 0.12, np.array([0.0030, 0.0030, 0.0150, 0.0150])),
    ]

    post_cases = {}
    for label, assumed_sigma, scale in noise_cases:
        post = sample_single_mcmc(
            y_obs,
            inv_solver,
            assumed_noise_std=assumed_sigma,
            sample_steps=steps,
            u_init=fit["u_opt"],
            step_scale=scale,
            n_draws=900,
            burn_in=300,
            seed=31,
        )
        post_cases[label] = post
        q_lo, q_hi = np.percentile(post["Q"], [5.0, 95.0])
        k_lo, k_hi = np.percentile(post["kappa"], [5.0, 95.0])
        print(
            f"{label} | acc={post['acc_rate']:.1%} | "
            f"Q 90% CI=[{q_lo:.3f}, {q_hi:.3f}] | kappa 90% CI=[{k_lo:.4f}, {k_hi:.4f}]"
        )

    return truth, post_cases


def main():
    truth_1, disc_res = experiment_discretization()
    true_sources, fit_1, fit_2 = experiment_two_sources()
    truth_3, noise_res = experiment_misspecified_noise()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: Matched vs Mismatched grid posteriors
    for label, (_, post) in disc_res.items():
        axes[0].scatter(post["Q"], post["kappa"], alpha=0.4, s=14, label=label)
    axes[0].scatter([truth_1["Q"]], [truth_1["kappa"]], color="red", marker="x", s=80, label="Truth")
    axes[0].set_title("1. Grid Mismatch vs Matched")
    axes[0].set_xlabel("Q")
    axes[0].set_ylabel("kappa")
    axes[0].legend(fontsize=8)

    # Panel 2: 2-Source localization on the plate
    tx = [s[0] for s in true_sources]
    ty = [s[1] for s in true_sources]
    axes[1].scatter(tx, ty, color="red", marker="x", s=90, label="True sources (2)")
    axes[1].scatter([fit_1["x_s"]], [fit_1["y_s"]], color="orange", marker="^", s=90, label="1-source fit")
    f2x = [s[0] for s in fit_2["sources"]]
    f2y = [s[1] for s in fit_2["sources"]]
    axes[1].scatter(f2x, f2y, color="tab:blue", marker="o", s=70, label="2-source fit")
    sx = [p[0] for p in DEFAULT_SENSORS]
    sy = [p[1] for p in DEFAULT_SENSORS]
    axes[1].scatter(sx, sy, color="gray", marker="s", s=30, alpha=0.6, label="Sensors")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("2. Two Sources Recovery")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].legend(fontsize=8, loc="lower left")

    # Panel 3: Misspecified noise scale effect on posterior width
    for label, post in noise_res.items():
        axes[2].scatter(post["Q"], post["kappa"], alpha=0.35, s=14, label=label)
    axes[2].scatter([truth_3["Q"]], [truth_3["kappa"]], color="red", marker="x", s=80, label="Truth")
    axes[2].set_title("3. Misspecified Noise Scale")
    axes[2].set_xlabel("Q")
    axes[2].set_ylabel("kappa")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("experiments_summary.png", dpi=150)
    print("\nSaved experiments_summary.png")


if __name__ == "__main__":
    main()