import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized


def solve_lid_cavity(N: int = 33, Re: float = 100.0, dt: float = 5e-3, n_steps: int = 1200, U_lid: float = 1.0):
    h = 1.0 / (N - 1)
    psi = np.zeros((N, N))
    omega = np.zeros((N, N))

    # Build interior Laplacian for -nabla^2 psi = omega
    m = N - 2
    I = sparse.eye(m, format="csc")
    D1 = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m), format="csc") / (h * h)
    L = sparse.kron(I, D1, format="csc") + sparse.kron(D1, I, format="csc")
    solve_poisson = factorized(L)

    for _ in range(n_steps):
        # Thom wall vorticity boundary conditions
        omega[0, :] = -2.0 * psi[1, :] / (h * h)                     # bottom y=0
        omega[-1, :] = -2.0 * (psi[-2, :] + U_lid * h) / (h * h)     # moving top lid y=1
        omega[:, 0] = -2.0 * psi[:, 1] / (h * h)                     # left x=0
        omega[:, -1] = -2.0 * psi[:, -2] / (h * h)                   # right x=1

        u = np.zeros_like(psi)
        v = np.zeros_like(psi)
        u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * h)
        v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * h)

        dwdx = (omega[1:-1, 2:] - omega[1:-1, :-2]) / (2.0 * h)
        dwdy = (omega[2:, 1:-1] - omega[:-2, 1:-1]) / (2.0 * h)
        lap_w = (omega[1:-1, 2:] + omega[1:-1, :-2] + omega[2:, 1:-1] + omega[:-2, 1:-1] - 4.0 * omega[1:-1, 1:-1]) / (h * h)

        omega[1:-1, 1:-1] += dt * (-u[1:-1, 1:-1] * dwdx - v[1:-1, 1:-1] * dwdy + (1.0 / Re) * lap_w)

        psi_int = solve_poisson(omega[1:-1, 1:-1].ravel()).reshape((m, m))
        psi[1:-1, 1:-1] = psi_int

    u_final = np.zeros_like(psi)
    u_final[-1, :] = U_lid
    u_final[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * h)
    v_final = np.zeros_like(psi)
    v_final[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * h)
    return psi, omega, u_final, v_final
