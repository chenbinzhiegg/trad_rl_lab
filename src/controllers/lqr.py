import numpy as np
from scipy.linalg import solve_continuous_are


class LQRController:
    """LQR for a linearized cart-pole.

    State order: [x, x_dot, theta, theta_dot]
    Uses a point-mass approximation with l = distance from hinge to pole COM.
    """

    def __init__(self, cart_mass=1.0, pole_mass=0.1, pole_com=0.25,
                 q_diag=(20.0, 1.0, 200.0, 5.0), r=1.0, limit=20.0):
        self.limit = limit
        self.cart_mass = cart_mass
        self.pole_mass = pole_mass
        self.pole_com = pole_com

        m = pole_mass
        M = cart_mass
        l = pole_com
        g = 9.81

        A = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -m * g / M, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, (M + m) * g / (M * l), 0.0],
        ])
        B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * l)]])

        Q = np.diag(q_diag)
        R = np.array([[r]])
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P).flatten()

    def act(self, x, x_dot, theta, theta_dot):
        state = np.array([x, x_dot, theta, theta_dot], dtype=float)
        u = -self.K @ state
        return float(np.clip(u, -self.limit, self.limit))
