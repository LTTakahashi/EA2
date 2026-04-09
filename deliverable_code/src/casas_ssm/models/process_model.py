import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class ProcessModelConfig:
    """Configuration for the Ornstein-Uhlenbeck Process Model."""
    dt: float = 1.0  # Default time step (will be overridden by event gaps)
    theta: float = 0.5  # Mean reversion strength (how fast it returns to center)
    sigma: float = 0.1  # Process noise magnitude (random walk intensity)
    mu: np.ndarray = None  # Mean position (e.g., center of home)
    adaptive_mu: bool = False  # Enable room-aware adaptive mean reversion
    room_centroids: Optional[Dict[int, np.ndarray]] = None  # cluster_id -> [x, y]

    def __post_init__(self):
        if self.mu is None:
            self.mu = np.zeros(4)  # Default to origin [x, y, vx, vy]

class OrnsteinUhlenbeckModel:
    """
    Continuous-Time Ornstein-Uhlenbeck Process Model for Human Movement.

    State: [x, y, vx, vy]^T
    Dynamics: dX = -theta * (X - mu) * dt + sigma * dW

    This models movement as a "tethered" random walk, where the resident
    tends to stay within the bounds of the home (mean reverting) rather
    than drifting off to infinity (pure Random Walk / Constant Velocity).

    **Adaptive Mode (Phase 2.6 Enhancement):**
    When adaptive_mu=True, the mean reversion point μ is room-aware:
    - Each sensor cluster (room) has a centroid [x, y]
    - μ dynamically updates based on most recent sensor cluster
    - Prevents filter fighting itself during cross-room transitions
    """

    def __init__(self, config: ProcessModelConfig):
        self.config = config
        self.state_dim = 4
        self.current_room_id = None  # Track current room for adaptive mu
        self.current_mu = config.mu.copy()  # Active mean reversion point

    def get_transition_matrix(self, dt: float) -> np.ndarray:
        """
        Computes the discrete-time transition matrix F(dt) from the continuous-time system.
        
        We use a DIRECT OU process on position with velocity damping:
        d(pos)/dt = vel
        d(vel)/dt = -theta_v * vel - theta_p * (pos - mu) + noise
        
        This provides mean-reversion in BOTH position and velocity, which is essential
        for indoor tracking where people tend to stay in rooms (mean-reverting position).
        
        For simplicity and stability, we use a decoupled model:
        - Position decays towards mu with rate theta
        - Velocity decays towards zero with rate theta
        
        State: [x, y, vx, vy]
        """
        theta = self.config.theta
        
        F = np.eye(4)
        
        if abs(theta) < 1e-6:
            # Nearly constant velocity
            F[0, 2] = dt
            F[1, 3] = dt
        else:
            decay = np.exp(-theta * dt)
            
            # Position: decays towards mu (handled in predict_state via affine shift)
            # x_new = mu + decay * (x_old - mu) + integral_term * v_old
            F[0, 0] = decay  # Position decay towards mu
            F[1, 1] = decay
            
            # Velocity contribution to position
            # Integral of velocity with decay: (1 - exp(-theta*dt)) / theta
            integral = (1 - decay) / theta
            F[0, 2] = integral
            F[1, 3] = integral
            
            # Velocity decay
            F[2, 2] = decay
            F[3, 3] = decay
        
        return F

    def get_process_noise(self, dt: float) -> np.ndarray:
        """
        Computes the discrete-time process noise covariance Q(dt).
        
        For Integrated OU, Q is derived from the stochastic integral.
        This is complex, but a standard approximation or closed form exists.
        
        Q_pos_pos ~ sigma^2 * dt^3 / 3 (for small theta)
        
        Let's use the exact closed form for Langevin equation:
        q11 = (sigma^2 / 2theta^3) * (2theta*dt - 3 + 4exp(-theta*dt) - exp(-2theta*dt))
        q12 = (sigma^2 / 2theta^2) * (1 - 2exp(-theta*dt) + exp(-2theta*dt))
        q22 = (sigma^2 / 2theta) * (1 - exp(-2theta*dt))
        
        We apply this to both X and Y dimensions independently.
        """
        theta = self.config.theta
        sigma = self.config.sigma
        
        # Avoid division by zero
        if theta < 1e-6:
            # Fallback to Constant Velocity (Wiener Process Acceleration)
            # Q = [dt^3/3, dt^2/2; dt^2/2, dt] * sigma^2
            q_pos = (dt**3 / 3) * sigma**2
            q_corr = (dt**2 / 2) * sigma**2
            q_vel = dt * sigma**2
        else:
            exp_t = np.exp(-theta * dt)
            exp_2t = np.exp(-2 * theta * dt)
            
            # Variance of Position
            q_pos = (sigma**2 / (2 * theta**3)) * (2*theta*dt - 3 + 4*exp_t - exp_2t)
            
            # Covariance of Position-Velocity
            q_corr = (sigma**2 / (2 * theta**2)) * (1 - 2*exp_t + exp_2t)
            
            # Variance of Velocity
            q_vel = (sigma**2 / (2 * theta)) * (1 - exp_2t)
            
        Q = np.zeros((4, 4))
        
        # X-dimension
        Q[0, 0] = q_pos
        Q[0, 2] = q_corr
        Q[2, 0] = q_corr
        Q[2, 2] = q_vel
        
        # Y-dimension
        Q[1, 1] = q_pos
        Q[1, 3] = q_corr
        Q[3, 1] = q_corr
        Q[3, 3] = q_vel
        
        return Q

    def update_adaptive_mu(self, room_id: int):
        """
        Update the mean reversion point based on current room (cluster).

        Args:
            room_id: Cluster ID of the sensor that just fired

        Notes:
            Only updates if adaptive_mu is enabled and room_centroids are provided.
            Uses exponential smoothing to avoid sudden jumps.
        """
        if not self.config.adaptive_mu or self.config.room_centroids is None:
            return  # No-op in fixed-mu mode

        if room_id not in self.config.room_centroids:
            # Unknown room, keep current mu
            return

        # Get target centroid for this room
        target_xy = self.config.room_centroids[room_id]  # [x, y]
        target_mu = np.array([target_xy[0], target_xy[1], 0.0, 0.0])  # [x, y, 0, 0]

        if self.current_room_id == room_id:
            # Same room, no change needed
            return

        # Room transition detected
        # Smooth transition: mu_new = alpha * target + (1-alpha) * current
        # Use alpha=0.3 to avoid sudden jumps that confuse the filter
        alpha = 0.3
        self.current_mu = alpha * target_mu + (1 - alpha) * self.current_mu
        self.current_room_id = room_id

    def predict_state(self, x: np.ndarray, dt: float) -> np.ndarray:
        """
        Predicts the next state mean given current state x and time step dt.
        Handles the affine shift for non-zero mean: x_next = mu + F(x - mu)

        Uses self.current_mu (which may be room-adaptive) instead of fixed config.mu.
        """
        F = self.get_transition_matrix(dt)
        mu = self.current_mu  # Use adaptive mu instead of fixed config.mu

        # Shift to origin, propagate, shift back
        x_centered = x - mu
        x_pred_centered = F @ x_centered
        x_pred = x_pred_centered + mu

        return x_pred
