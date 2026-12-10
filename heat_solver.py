import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Five sensors: four corners-ish plus the centre of the [0, 1] x [0, 1] plate
DEFAULT_SENSORS = [
    (0.25, 0.25),
    (0.75, 0.25),
    (0.25, 0.75),
    (0.75, 0.75),
    (0.50, 0.50),
]


class HeatSolver2D:
    """2D heat equation solver using implicit Backward Euler on [0, 1]^2."""

    def __init__(self, nx=25, ny=25, t_end=1.0, n_steps=20):
        """splitting the domain into nx x ny grid points and n_steps time steps."""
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
        """ Create the discrete Laplacian operator for the interior grid points using finite differences.
        The Laplacian is a sparse matrix of size (mx * my) x (mx * my), where mx = nx - 2 and my = ny - 2 are the number of interior points in x and y directions.
        The boundary points are assumed to be fixed at zero (Dirichlet boundary conditions)."""
        # Only interior grid points are unknowns; outer edges stay at u = 0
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
        # Accept either [(x_s, y_s, Q), ...] or a single (x_s, y_s, Q) tuple
        if isinstance(sources[0], (int, float)):
            sources = [sources]

        X, Y = np.meshgrid(self.x, self.y)
        total_field = np.zeros_like(X, dtype=float)
        for x_s, y_s, Q in sources:
            r2 = (X - x_s) ** 2 + (Y - y_s) ** 2
            blob = np.exp(-0.5 * r2 / (width ** 2))
            total = np.trapezoid(np.trapezoid(blob, self.x, axis=1), self.y, axis=0)
            total_field += Q * blob / max(float(total), 1e-12)
        return total_field

    def simulate(self, kappa, x_s=None, y_s=None, Q=None, width=0.08, sources=None):
        if sources is None:
            sources = [(x_s, y_s, Q)]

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

    def predict_sensors(
        self, kappa, x_s=None, y_s=None, Q=None, sensor_coords=DEFAULT_SENSORS,
        width=0.08, sample_steps=None, sources=None
    ):
        history = self.simulate(kappa=kappa, x_s=x_s, y_s=y_s, Q=Q, width=width, sources=sources)
        return self.sample_sensors(history, sensor_coords=sensor_coords, sample_steps=sample_steps)


    def _interp_point(self, field, sx, sy):
        # Bilinear interpolation at continuous sensor coordinate (sx, sy)
        fx = np.clip((sx - self.x[0]) / self.dx, 0.0, self.nx - 1.000001)
        fy = np.clip((sy - self.y[0]) / self.dy, 0.0, self.ny - 1.000001)
        ix, iy = int(np.floor(fx)), int(np.floor(fy))
        tx, ty = fx - ix, fy - iy

        top = (1.0 - tx) * field[iy, ix] + tx * field[iy, ix + 1]
        bot = (1.0 - tx) * field[iy + 1, ix] + tx * field[iy + 1, ix + 1]
        return float((1.0 - ty) * top + ty * bot)

    def sample_sensors(self, history, sensor_coords=DEFAULT_SENSORS, sample_steps=None):
        steps = [self.n_steps // 2, self.n_steps] if sample_steps is None else sample_steps
        coords = list(sensor_coords)
        vals = [
            self._interp_point(history[t_idx], sx, sy)
            for t_idx in steps
            for sx, sy in coords
        ]
        return np.array(vals, dtype=float)



def generate_synthetic_data(truth_params=None, noise_std=0.015, seed=7):
    # Generate data on a finer grid/time-step than the inversion solver uses
    if truth_params is None:
        truth_params = {"x_s": 0.62, "y_s": 0.38, "Q": 6.0, "kappa": 0.08, "width": 0.08}

    rng = np.random.default_rng(seed)
    fine_solver = HeatSolver2D(nx=41, ny=41, t_end=1.0, n_steps=40)
    steps = [10, 20, 30, 40]

    clean = fine_solver.predict_sensors(
        kappa=truth_params["kappa"],
        x_s=truth_params["x_s"],
        y_s=truth_params["y_s"],
        Q=truth_params["Q"],
        sensor_coords=DEFAULT_SENSORS,
        width=truth_params["width"],
        sample_steps=steps,
    )
    y_obs = clean + rng.normal(0.0, noise_std, size=clean.shape)

    return {
        "y_obs": y_obs,
        "clean": clean,
        "noise_std": noise_std,
        "sensor_coords": DEFAULT_SENSORS,
        "truth": truth_params,
        "truth_steps": steps,
    }