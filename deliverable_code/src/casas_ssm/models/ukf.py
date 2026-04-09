import numpy as np
from typing import Optional, Tuple
from .process_model import OrnsteinUhlenbeckModel
from .observation_model import BinarySensorLikelihood

class UnscentedKalmanFilter:
    """
    Single-Target Continuous-Time Unscented Kalman Filter (CT-UKF).
    
    Handles:
    1. Continuous-time prediction (using OU Process Model)
    2. Discrete-time updates (using Binary Sensor Likelihood)
    3. Non-linearities via Unscented Transform (Sigma Points)
    """
    
    def __init__(self,
                 process_model: OrnsteinUhlenbeckModel,
                 observation_model: BinarySensorLikelihood,
                 initial_state: np.ndarray,
                 initial_cov: np.ndarray,
                 alpha: float = 0.1,
                 beta: float = 2.0,
                 kappa: float = 0.0,
                 sensor_to_cluster: Optional[dict] = None):

        self.process_model = process_model
        self.observation_model = observation_model
        self.sensor_to_cluster = sensor_to_cluster  # Map sensor_id -> cluster_id

        # State
        self.x = initial_state.copy() # Mean [x, y, vx, vy]
        self.P = initial_cov.copy()   # Covariance

        # UKF Parameters (Merwe Scaled Sigma Points)
        self.n = len(initial_state)
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.lam = alpha**2 * (self.n + kappa) - self.n

        # Weights
        self.Wm, self.Wc = self._compute_weights()
        
        # History tracking for smoother (adaptive μ)
        self.mu_history = []

    def _compute_weights(self):
        """Computes weights for mean and covariance."""
        Wm = np.full(2 * self.n + 1, 0.5 / (self.n + self.lam))
        Wc = np.full(2 * self.n + 1, 0.5 / (self.n + self.lam))
        
        Wm[0] = self.lam / (self.n + self.lam)
        Wc[0] = self.lam / (self.n + self.lam) + (1 - self.alpha**2 + self.beta)
        
        return Wm, Wc

    def _generate_sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Generates 2n+1 sigma points."""
        sigmas = np.zeros((2 * self.n + 1, self.n))
        sigmas[0] = x
        
        # Square root of P (Cholesky)
        try:
            S = np.linalg.cholesky((self.n + self.lam) * P)
        except np.linalg.LinAlgError:
            # Fallback for numerical instability (add epsilon)
            S = np.linalg.cholesky((self.n + self.lam) * (P + np.eye(self.n) * 1e-6))
            
        for i in range(self.n):
            sigmas[i + 1] = x + S[i]
            sigmas[self.n + i + 1] = x - S[i]
            
        return sigmas

    def predict(self, dt: float, last_sensor_id: Optional[str] = None):
        """
        Time Update Step (Prediction).
        Propagates state and covariance forward by dt.

        Args:
            dt: Time step since last update
            last_sensor_id: Most recent sensor that fired (for adaptive mu)
        """
        # Update adaptive mu based on last sensor (if enabled)
        if last_sensor_id and self.sensor_to_cluster:
            room_id = self.sensor_to_cluster.get(last_sensor_id)
            if room_id is not None:
                self.process_model.update_adaptive_mu(room_id)

        # Store current μ for smoother
        self.mu_history.append(self.process_model.current_mu.copy())

        # Get transition matrices
        F = self.process_model.get_transition_matrix(dt)
        Q = self.process_model.get_process_noise(dt)

        # Predict state and covariance
        self.x = self.process_model.predict_state(self.x, dt)
        self.P = F @ self.P @ F.T + Q

    def update(self, sensor_id: str, measurement: float = 1.0):
        """
        Measurement Update Step (Correction).
        Corrects state based on sensor observation.
        
        Args:
            sensor_id: ID of the sensor that fired.
            measurement: Observed value (usually 1.0 for binary "fired").
        """
        # 1. Generate Sigma Points from predicted state
        sigmas = self._generate_sigma_points(self.x, self.P)
        
        # 2. Transform Sigma Points through Observation Model (Non-linear h(x))
        zs = np.array([self.observation_model.measurement_function(s, sensor_id) for s in sigmas])
        zs = zs.flatten() # Scalar measurement
        
        # 3. Compute Predicted Mean and Covariance of Measurement
        z_mean = np.dot(self.Wm, zs)
        z_diff = zs - z_mean
        
        R = self.observation_model.get_measurement_noise(z_mean)
        S = np.dot(self.Wc * z_diff, z_diff) + R[0,0]
        
        # 4. Compute Cross-Covariance
        x_diff = sigmas - self.x
        Pxz = np.dot(self.Wc * x_diff.T, z_diff)
        
        # 5. Kalman Gain
        K = Pxz / S
        
        # 6. Update State and Covariance
        y = measurement - z_mean # Residual
        self.x = self.x + K * y
        self.P = self.P - np.outer(K, K) * S
        
        self._ensure_positive_definite()

    def _ensure_positive_definite(self):
        """Enforces symmetry and positive definiteness of covariance matrix."""
        # 1. Enforce Symmetry
        self.P = (self.P + self.P.T) / 2
        
        # 2. Check Eigenvalues and clip
        eigvals, eigvecs = np.linalg.eigh(self.P)
        
        # Clip eigenvalues: min 1e-8, max 1e6 (prevent explosion)
        eigvals = np.clip(eigvals, 1e-8, 1e6)
        
        self.P = eigvecs @ np.diag(eigvals) @ eigvecs.T
        self.P = (self.P + self.P.T) / 2  # Re-enforce symmetry
