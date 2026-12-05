import numpy as np


class PIDController:
    """PD/PID on pole angle, plus soft cart-position feedback.

    u = kp*theta + kd*theta_dot + ki*integral - kx*x - kv*x_dot
    Positive u pushes the cart in +x.
    """

    def __init__(self, kp=30.0, kd=5.0, ki=0.0, kx=2.0, kv=2.0, limit=20.0):
        self.kp = kp
        self.kd = kd
        self.ki = ki
        self.kx = kx
        self.kv = kv
        self.limit = limit
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def act(self, theta, theta_dot, x, x_dot, dt):
        self.integral += theta * dt
        u = (
            self.kp * theta
            + self.kd * theta_dot
            + self.ki * self.integral
            - self.kx * x
            - self.kv * x_dot
        )
        return float(np.clip(u, -self.limit, self.limit))
