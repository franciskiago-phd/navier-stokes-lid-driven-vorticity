import numpy as np
from cavity_ns import solve_lid_cavity


def test_lid_cavity_re100_vortex_minimum():
    psi, _, u, _ = solve_lid_cavity(N=33, Re=100.0, dt=4e-3, n_steps=1600)
    assert np.all(np.isfinite(psi))
    # Primary clockwise vortex produces negative streamfunction minimum around -0.103 at Re=100
    psi_min = float(np.min(psi))
    assert -0.12 < psi_min < -0.08
    # Horizontal velocity at vertical centerline crosses zero near vortex core
    u_center = u[:, 16]
    assert np.min(u_center) < -0.15
