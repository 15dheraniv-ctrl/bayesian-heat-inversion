import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from heat_solver import DEFAULT_SENSORS, HeatSolver2D, generate_synthetic_data
from run_inversion import fit_tikhonov, sample_posterior


def fit_two_sources(y_obs, solver, reg_lambda=0.02, sample_steps=None):
    steps = [solver.n_steps // 2, solver.n_steps] if sample_steps is None else sample_steps
    p_mean = np.array([0.35, 0.65, np.log(4.0), 0.65, 0.35, np.log(4.0), np.log(0.10)])
    p_std = np.array([0.35, 0.35, 0.70, 0.35, 0.35, 0.70, 0.70])
    lo = np.array([0.05, 0.05, -5.0, 0.05, 0.05, -5.0, -6.0])
    hi = np.array([0.95, 0.95, 5.0, 0.95, 0.95, 5.0, 2.0])

    def unpack_two(u):
        return (
            float(np.clip(u[0], 0.05, 0.95)),
            float(np.clip(u[1], 0.05, 0.95)),
            float(np.exp(np.clip(u[2], -5.0, 5.0))),
            float(np.clip(u[3], 0.05, 0.95)),
            float(np.clip(u[4], 0.05, 0.95)),
            float(np.exp(np.clip(u[5], -5.0, 5.0))),
            float(np.exp(np.clip(u[6], -6.0, 2.0))),
        )

    def residuals(u):
        x1, y1, Q1, x2, y2, Q2, kappa = unpack_two(u)
        pred = solver.predict_sensors(
            kappa=kappa, sources=[(x1, y1, Q1), (x2, y2, Q2)], sample_steps=steps
        )
        return np.concatenate([pred - y_obs, np.sqrt(reg_lambda) * ((u - p_mean) / p_std)])

    res = least_squares(residuals, x0=p_mean.copy(), bounds=(lo, hi))
    x1, y1, Q1, x2, y2, Q2, kappa = unpack_two(res.x)
    pred = solver.predict_sensors(
        kappa=kappa, sources=[(x1, y1, Q1), (x2, y2, Q2)], sample_steps=steps
    )
    return {
        "sources": [(x1, y1, Q1), (x2, y2, Q2)],
        "kappa": kappa,
        "rmse": float(np.sqrt(np.mean((pred - y_obs) ** 2))),
    }


def experiment_discretization():
    print("\n--- 1. Discretization Mismatch vs. Matching Grid ---")
    data = generate_synthetic_data(noise_std=0.015, seed=7)
    y_obs, truth = data["y_obs"], data["truth"]

    cases = [
        ("Coarse (21x21)", HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20), [5, 10, 15, 20]),
        ("Matched (41x41)", HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40), [10, 20, 30, 40]),
    ]

    out = {}
    for label, solver, steps in cases:
        tik = fit_tikhonov(y_obs, solver, reg_lambda=0.05, sample_steps=steps)
        post = sample_posterior(
            y_obs, solver, noise_std=data["noise_std"], sample_steps=steps, u_init=tik["u_opt"]
        )
        out[label] = (tik, post)
        print(f"{label}: Q_tik={tik['Q']:.4f}, kappa_tik={tik['kappa']:.4f}")
    return truth, out


def experiment_two_sources():
    print("\n--- 2. Two Heat Sources (1-Source vs. 2-Source Fit) ---")
    true_sources = [(0.30, 0.70, 4.0), (0.72, 0.32, 5.0)]
    true_kappa, noise_std = 0.08, 0.015

    rng = np.random.default_rng(19)
    fine = HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40)
    clean = fine.predict_sensors(kappa=true_kappa, sources=true_sources, sample_steps=[10, 20, 30, 40])
    y_obs = clean + rng.normal(0.0, noise_std, size=clean.shape)

    inv = HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20)
    steps = [5, 10, 15, 20]

    fit_1 = fit_tikhonov(y_obs, inv, reg_lambda=0.02, sample_steps=steps)
    fit_2 = fit_two_sources(y_obs, inv, reg_lambda=0.02, sample_steps=steps)

    print(f"1-source fit: ({fit_1['x_s']:.3f}, {fit_1['y_s']:.3f}, Q={fit_1['Q']:.2f})")
    print(f"2-source fit: {[(round(x, 3), round(y, 3), round(q, 2)) for x, y, q in fit_2['sources']]} | RMSE={fit_2['rmse']:.5f}")
    return true_sources, fit_1, fit_2


def experiment_misspecified_noise():
    print("\n--- 3. Misspecified Noise Scale ---")
    data = generate_synthetic_data(noise_std=0.04, seed=23)
    y_obs, truth = data["y_obs"], data["truth"]

    inv = HeatSolver2D(nx=21, ny=21, t_end=1.0, n_steps=20)
    steps = [5, 10, 15, 20]
    tik = fit_tikhonov(y_obs, inv, reg_lambda=0.05, sample_steps=steps)

    out = {}
    for label, assumed_sigma in [
        ("Underestimated (0.01)", 0.01),
        ("Well-specified (0.04)", 0.04),
        ("Overestimated  (0.12)", 0.12),
    ]:
        post = sample_posterior(
            y_obs, inv, noise_std=assumed_sigma, sample_steps=steps, u_init=tik["u_opt"]
        )
        out[label] = post
        q_lo, q_hi = np.percentile(post["Q"], [5.0, 95.0])
        print(f"{label}: Q 90% CI = [{q_lo:.3f}, {q_hi:.3f}]")
    return truth, out


def main():
    truth_1, disc_res = experiment_discretization()
    true_sources, fit_1, fit_2 = experiment_two_sources()
    truth_3, noise_res = experiment_misspecified_noise()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for label, (_, post) in disc_res.items():
        axes[0].scatter(post["Q"], post["kappa"], alpha=0.4, s=14, label=label)
    axes[0].scatter([truth_1["Q"]], [truth_1["kappa"]], color="red", marker="x", s=80, label="Truth")
    axes[0].set_title("1. Grid Mismatch vs Matched")
    axes[0].set_xlabel("Q")
    axes[0].set_ylabel("kappa")
    axes[0].legend(fontsize=8)

    axes[1].scatter([s[0] for s in true_sources], [s[1] for s in true_sources], color="red", marker="x", s=90, label="Truth (2)")
    axes[1].scatter([fit_1["x_s"]], [fit_1["y_s"]], color="orange", marker="^", s=90, label="1-source fit")
    axes[1].scatter([s[0] for s in fit_2["sources"]], [s[1] for s in fit_2["sources"]], color="tab:blue", s=70, label="2-source fit")
    axes[1].scatter([p[0] for p in DEFAULT_SENSORS], [p[1] for p in DEFAULT_SENSORS], color="gray", marker="s", s=30, alpha=0.6, label="Sensors")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("2. Two Sources Recovery")
    axes[1].legend(fontsize=8, loc="lower left")

    for label, post in noise_res.items():
        axes[2].scatter(post["Q"], post["kappa"], alpha=0.35, s=14, label=label)
    axes[2].scatter([truth_3["Q"]], [truth_3["kappa"]], color="red", marker="x", s=80, label="Truth")
    axes[2].set_title("3. Misspecified Noise")
    axes[2].set_xlabel("Q")
    axes[2].set_ylabel("kappa")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("experiments_summary.png", dpi=150)
    print("\nSaved experiments_summary.png")


if __name__ == "__main__":
    main()