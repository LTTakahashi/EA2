import numpy as np
from typing import List, Tuple, Optional
from .ukf import UnscentedKalmanFilter

class UnscentedKalmanSmoother:
    """
    Unscented Rauch-Tung-Striebel (URTS) Smoother.
    
    Performs a backward pass over the filtered estimates to compute the smoothed
    state distribution P(x_k | z_1:T).
    
    Algorithm:
    1. Run UKF Forward Filter -> Store means (x), covariances (P), and predicted means/covs (x_pred, P_pred).
    2. Backward Pass from k = T-1 to 0:
       - Compute Smoother Gain C_k = P_k * F^T * P_{k+1|k}^-1 (Linear approx)
       - Or use Unscented Transform for cross-covariance P_{x_k, x_{k+1}}
       
    For the additive noise case with linear process model (OU), the standard RTS smoother equations
    can be applied if we use the linearized F matrix. Since our OU process IS linear,
    we can use the standard RTS smoother equations using the F matrix from the process model.
    
    x_s[k] = x[k] + C[k] * (x_s[k+1] - x_pred[k+1])
    P_s[k] = P[k] + C[k] * (P_s[k+1] - P_pred[k+1]) * C[k]^T
    C[k] = P[k] * F^T * P_pred[k+1]^-1
    
    **Adaptive μ Support:**
    When using adaptive mean reversion, the smoother needs access to the μ values
    used during forward filtering to correctly compute predictions.
    """
    
    def __init__(self, ukf: UnscentedKalmanFilter):
        self.ukf = ukf
        
    def smooth(self, forward_states: List[np.ndarray], forward_covs: List[np.ndarray], 
               dts: List[float], mu_history: Optional[List[np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Runs the RTS smoother.
        
        Args:
            forward_states: List of filtered state means [x_0, ..., x_T]
            forward_covs: List of filtered covariances [P_0, ..., P_T]
            dts: List of time steps [dt_0, ..., dt_{T-1}] (dt_k is time from k to k+1)
            mu_history: Optional list of μ values used during forward filtering
                       (for adaptive μ mode). If None, uses current process model μ.
            
        Returns:
            smoothed_states: Array of smoothed means
            smoothed_covs: Array of smoothed covariances
        """
        n_steps = len(forward_states)
        x_smooth = [np.zeros_like(x) for x in forward_states]
        P_smooth = [np.zeros_like(P) for P in forward_covs]
        
        # Initialize with last filtered state
        x_smooth[-1] = forward_states[-1]
        P_smooth[-1] = forward_covs[-1]
        
        # Get process model reference
        pm = self.ukf.process_model
        
        # Backward Pass
        for k in range(n_steps - 2, -1, -1):
            dt = dts[k]
            x_k = forward_states[k]
            P_k = forward_covs[k]
            
            # Get F and Q matrices
            F = pm.get_transition_matrix(dt)
            Q = pm.get_process_noise(dt)
            
            # Use historical μ if provided (for adaptive mode)
            if mu_history is not None and k < len(mu_history):
                mu_k = mu_history[k]
            else:
                mu_k = pm.current_mu
            
            # Predict x_{k+1} from x_k using OU dynamics with correct μ
            # x_pred = mu + F @ (x - mu)
            x_centered = x_k - mu_k
            x_pred = mu_k + F @ x_centered
            P_pred = F @ P_k @ F.T + Q
            
            # Ensure P_pred is well-conditioned
            P_pred = (P_pred + P_pred.T) / 2
            eigvals = np.linalg.eigvalsh(P_pred)
            if np.min(eigvals) < 1e-8:
                P_pred += np.eye(4) * 1e-6
            
            # Compute Smoother Gain C_k
            try:
                C_k = P_k @ F.T @ np.linalg.inv(P_pred)
            except np.linalg.LinAlgError:
                C_k = np.zeros_like(P_k)
            
            # Update Smoothed Estimate
            x_smooth[k] = x_k + C_k @ (x_smooth[k+1] - x_pred)
            
            # Update Smoothed Covariance
            P_smooth[k] = P_k + C_k @ (P_smooth[k+1] - P_pred) @ C_k.T
            
            # Ensure positive definiteness
            P_smooth[k] = (P_smooth[k] + P_smooth[k].T) / 2
            eigvals, eigvecs = np.linalg.eigh(P_smooth[k])
            eigvals = np.clip(eigvals, 1e-8, 1e6)
            P_smooth[k] = eigvecs @ np.diag(eigvals) @ eigvecs.T
            
        return np.array(x_smooth), np.array(P_smooth)
