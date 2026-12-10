import numpy as np
from heat_solver import DEFAULT_SENSORS, HeatSolver2D, generate_synthetic_data


def test_boundary_conditions_and_positivity():
    solver = HeatSolver2D(nx=15, ny=15, t_end=0.5, n_steps=10)
    hist = solver.simulate(kappa=0.1, x_s=0.5, y_s=0.5, Q=5.0)

    assert hist.shape == (11, 15, 15)
    assert np.allclose(hist[:, 0, :], 0.0)
    assert np.allclose(hist[:, -1, :], 0.0)
    assert np.allclose(hist[:, :, 0], 0.0)
    assert np.allclose(hist[:, :, -1], 0.0)
    assert np.min(hist) >= -1e-12


def test_sensor_output_shape():
    solver = HeatSolver2D(nx=15, ny=15, t_end=0.5, n_steps=10)
    preds = solver.predict_sensors(
        kappa=0.1, x_s=0.5, y_s=0.5, Q=5.0, sensor_coords=DEFAULT_SENSORS, sample_steps=[5, 10]
    )
    assert preds.shape == (2 * len(DEFAULT_SENSORS),)
    assert np.all(np.isfinite(preds))


def test_synthetic_data_generation():
    data = generate_synthetic_data(noise_std=0.01, seed=123)
    assert data["y_obs"].shape == data["clean"].shape
    assert np.std(data["y_obs"] - data["clean"]) < 0.05