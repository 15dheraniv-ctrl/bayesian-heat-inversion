import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from heat_solver import DEFAULT_SENSORS, HeatSolver2D, generate_synthetic_data

# Working vector u = [x_s, y_s, log(Q), log(kappa)]
# log-parameterizing Q and kappa keeps them strictly positive
PRIOR_MEAN = np.array([0.50, 0.50, np.log(5.0), np.log(0.10)], dtype=float)
PRIOR_STD = np.array([0.35, 0.35, 0.70, 0.70], dtype=float)

BOUNDS_LO = np.array([0.05, 0.05, -5.0, -6.0])
BOUNDS_HI = np.array([0.95, 0.95, 5.0, 2.0])


def unpack(u):
    x_s = float(np.clip(u[0], 0.05, 0.95))
    y_s = float(np.clip(u[1], 0.05, 0.95))
    Q = float(np.exp(np.clip(u[2], -5.0, 5.0)))
    kappa = float(np.exp(np.clip(u[3], -6.0, 2.0)))
    return x_s, y_s, Q, kappa


def fit_tikhonov(y_obs, solver, reg_lambda=0.05, sample_steps=None):
    steps = [solver.n_steps // 2, solver.n_steps] if sample_steps is None else sample_steps

    def residuals(u):
        x_s, y_s, Q, kappa = unpack(u)
        pred = solver.predict_sensors(
            kappa=kappa, x_s=x_s, y_s=y_s, Q=Q, sensor_coords=DEFAULT_SENSORS, sample_steps=steps
        )
        data_err = pred - y_obs
        pen = np.sqrt(reg_lambda) * ((u - PRIOR_MEAN) / PRIOR_STD)
        return np.concatenate([data_err, pen])

    res = least_squares(residuals, x0=PRIOR_MEAN.copy(), bounds=(BOUNDS_LO, BOUNDS_HI))
    x_s, y_s, Q, kappa = unpack(res.x)
    pred = solver.predict_sensors(
        kappa=kappa, x_s=x_s, y_s=y_s, Q=Q, sensor_coords=DEFAULT_SENSORS, sample_steps=steps
    )

    return {
        "x_s": x_s,
        "y_s": y_s,
        "Q": Q,
        "kappa": kappa,
        "u_opt": res.x,
        "data_norm": float(np.linalg.norm(pred - y_obs)),
        "reg_norm": float(np.linalg.norm((res.x - PRIOR_MEAN) / PRIOR_STD)),
    }


def sweep_l_curve(y_obs, solver, sample_steps):
    out = []
    for lam in np.logspace(-4, 1, 10):
        fit = fit_tikhonov(y_obs, solver, reg_lambda=float(lam), sample_steps=sample_steps)
        fit["lambda"] = float(lam)
        out.append(fit)
    return out


def log_posterior(u, y_obs, solver, noise_std, sample_steps):
    x_s, y_s, Q, kappa = unpack(u)
    if not (0.05 < x_s < 0.95 and 0.05 < y_s < 0.95):
        return -np.inf

    pred = solver.predict_sensors(
        kappa=kappa, x_s=x_s, y_s=y_s, Q=Q, sensor_coords=DEFAULT_SENSORS, sample_steps=sample_steps
    )
    ll = -0.5 * np.sum(((y_obs - pred) / noise_std) ** 2)
    lp = -0.5 * np.sum(((u - PRIOR_MEAN) / PRIOR_STD) ** 2)
    return float(ll + lp)


def sample_posterior(y_obs, solver, noise_std, sample_steps, u_init, n_draws=1500, burn_in=200, seed=42):
    # Random-walk Metropolis-Hastings starting from the Tikhonov fit
    rng = np.random.default_rng(seed)
    step_scale = np.array([0.0003, 0.0003, 0.0015, 0.0015]) / 2

    u_curr = u_init.copy()
    lp_curr = log_posterior(u_curr, y_obs, solver, noise_std, sample_steps)

    total = burn_in + n_draws
    chain = np.empty((total, 4), dtype=float)
    accepted = 0

    for i in range(total):
        u_prop = u_curr + rng.normal(0.0, step_scale)
        lp_prop = log_posterior(u_prop, y_obs, solver, noise_std, sample_steps)

        if np.log(rng.uniform()) < (lp_prop - lp_curr):
            u_curr = u_prop
            lp_curr = lp_prop
            accepted += 1
        chain[i] = u_curr

    print(f"MCMC acceptance rate: {accepted / total:.1%}")
    samples = np.array([unpack(u) for u in chain[burn_in:]])
    return {
        "x_s": samples[:, 0],
        "y_s": samples[:, 1],
        "Q": samples[:, 2],
        "kappa": samples[:, 3],
    }

def main():
    data = generate_synthetic_data(noise_std=0.05, seed=7)
    y_obs = data["y_obs"]
    truth = data["truth"]

    # Coarser mesh than the synthetic data generator so we aren't inverting on the exact same grid
    inv_solver = HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20)
    steps = [5, 10, 15, 20]

    tik = fit_tikhonov(y_obs, inv_solver, reg_lambda=0.05, sample_steps=steps)
    # l_curve = sweep_l_curve(y_obs, inv_solver, sample_steps=steps)
    post = sample_posterior(
        y_obs,
        inv_solver,
        noise_std=data["noise_std"],
        sample_steps=steps,
        u_init=tik["u_opt"],
    )

    print("Parameter | Truth    | Tikhonov | Post Med | 90% CI")
    for k in ["x_s", "y_s", "Q", "kappa"]:
        draws = post[k]
        med = float(np.median(draws))
        lo, hi = np.percentile(draws, [5.0, 95.0])
        print(f"{k:9s} | {truth[k]:8.4f} | {tik[k]:8.4f} | {med:8.4f} | [{lo:7.4f}, {hi:7.4f}]")

    fig, (ax_l, ax_q) = plt.subplots(1, 2, figsize=(10, 4))

    # # ax_l.loglog([r["data_norm"] for r in l_curve], [r["reg_norm"] for r in l_curve], marker="o")
    # ax_l.set_xlabel("Data residual norm")
    # ax_l.set_ylabel("Regularization norm")
    # ax_l.set_title("L-curve")

    ax_q.scatter(post["Q"], post["kappa"], alpha=0.45, s=15, label="Posterior draws")
    ax_q.scatter([truth["Q"]], [truth["kappa"]], color="red", marker="x", s=80, label="Truth")
    ax_q.set_xlabel("Q")
    ax_q.set_ylabel("kappa")
    ax_q.set_title("Q vs kappa")
    ax_q.legend()

    plt.tight_layout()
    plt.savefig("inversion_summary.png", dpi=150)
    print("Saved inversion_summary.png")


if __name__ == "__main__":
    main()