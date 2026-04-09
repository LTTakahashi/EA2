import numpy as np
from dataclasses import dataclass

@dataclass
class SensorConfig:
    """Configuration for a single sensor."""
    sensor_id: str
    location: np.ndarray  # [x, y]
    radius: float = 2.0   # Sensitivity radius (meters)
    decay_rate: float = 0.5 # How fast likelihood drops off

class BinarySensorLikelihood:
    """
    Observation Model for Binary Sensors (Motion/Door).
    
    Unlike linear Gaussian models (z = Hx + v), binary sensors are highly non-linear.
    They fire (z=1) only when the target is "close" to the sensor.
    
    We model the likelihood P(z=1 | x) as a soft radial basis function (RBF) or sigmoid.
    
    L(x) = exp( - ||pos - sensor_pos||^2 / (2 * radius^2) )
    
    This "soft" likelihood allows the UKF to compute gradients (via sigma points)
    and "pull" the state estimate towards the firing sensor.
    """
    
    def __init__(self, sensors: dict[str, SensorConfig]):
        """
        Args:
            sensors: Dict mapping sensor_id to SensorConfig
        """
        self.sensors = sensors

    def measurement_function(self, state: np.ndarray, sensor_id: str) -> np.ndarray:
        """
        Predicts the measurement (probability of firing) given the state.
        
        h(x) = P(z=1 | x)
        
        Args:
            state: [x, y, vx, vy]
            sensor_id: ID of the sensor that fired
            
        Returns:
            z_pred: Predicted measurement (scalar probability 0-1)
        """
        if sensor_id not in self.sensors:
            # Fallback for unknown sensors (should be handled by mapper, but safety first)
            return np.array([0.0])
            
        sensor = self.sensors[sensor_id]
        pos = state[:2] # [x, y]
        sensor_pos = sensor.location
        
        # Euclidean distance squared
        dist_sq = np.sum((pos - sensor_pos)**2)
        
        # Gaussian Likelihood (unnormalized, max 1.0 at center)
        # prob = exp( -dist^2 / (2 * R^2) )
        prob = np.exp(-dist_sq / (2 * sensor.radius**2))
        
        return np.array([prob])

    def get_measurement_noise(self, prob: float) -> np.ndarray:
        """
        Returns measurement noise covariance R.
        
        For binary sensors, the "noise" is related to the uncertainty of the firing.
        If the model predicts 0.9 probability and we observe 1, the residual is small.
        
        We can model R as a constant or dependent on the probability.
        Let's use a constant R for stability in the UKF.
        """
        return np.array([[0.5]]) # Tunable parameter
