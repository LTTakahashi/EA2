import numpy as np
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.models.ukf import UnscentedKalmanFilter
from casas_ssm.models.uks import UnscentedKalmanSmoother

def generate_synthetic_data(duration=60, dt=0.5):
    """Generates a synthetic trajectory using the OU process model."""
    t = np.arange(0, duration, dt)
    n_steps = len(t)
    
    # OU Parameters matching the verification config
    theta = 0.1
    sigma = 0.1 # Low noise for smooth trajectory
    mu = np.array([5.0, 5.0, 0.0, 0.0])
    
    states = np.zeros((n_steps, 4))
    states[0] = mu # Start at mean
    
    # Simulate
    for i in range(1, n_steps):
        # Euler-Maruyama integration
        prev_state = states[i-1]
        
        # Deterministic part: dx = -theta(x-mu)dt
        # We use the exact transition matrix for stability
        decay = np.exp(-theta * dt)
        integral = (1 - decay) / theta
        
        F = np.eye(4)
        F[0, 2] = integral
        F[1, 3] = integral
        F[2, 2] = decay
        F[3, 3] = decay
        
        # Stochastic part: Q
        # Approximate Q for simulation
        q_pos = (dt**3 / 3) * sigma**2
        q_vel = dt * sigma**2
        noise = np.random.multivariate_normal(
            mean=np.zeros(4),
            cov=np.diag([q_pos, q_pos, q_vel, q_vel])
        )
        
        # Affine shift
        x_centered = prev_state - mu
        x_next_centered = F @ x_centered + noise
        states[i] = x_next_centered + mu
        
    return t, states

def run_verification():
    print("Initializing RTS Smoother Verification...")
    
    # 1. Setup (Same as UKF verification)
    sensors = {}
    for i in range(10):
        for j in range(10):
            sid = f"S_{i}_{j}"
            sensors[sid] = SensorConfig(sid, np.array([i, j]), radius=2.5)
            
    obs_model = BinarySensorLikelihood(sensors)
    proc_config = ProcessModelConfig(dt=0.5, theta=0.1, sigma=0.1, mu=np.array([5.0, 5.0, 0.0, 0.0]))
    proc_model = OrnsteinUhlenbeckModel(proc_config)
    
    t, true_states = generate_synthetic_data()
    
    ukf = UnscentedKalmanFilter(
        proc_model, obs_model, 
        initial_state=true_states[0], 
        initial_cov=np.eye(4) * 2.0,
        alpha=1.0, beta=2.0, kappa=0.0
    )
    
    # 2. Run Filter (Forward Pass)
    forward_states = [ukf.x.copy()]
    forward_covs = [ukf.P.copy()]
    dts = []
    
    for i in range(len(t)):
        dt = 0.5
        dts.append(dt)
        
        # Simulate Observation
        true_pos = true_states[i, :2]
        fired_sensors = []
        for sid, sensor in sensors.items():
            dist = np.linalg.norm(true_pos - sensor.location)
            prob = np.exp(-dist**2 / (2 * sensor.radius**2))
            if np.random.random() < prob:
                fired_sensors.append(sid)
        
        ukf.predict(dt)
        for sid in fired_sensors:
            ukf.update(sid, measurement=1.0)
            
        forward_states.append(ukf.x.copy())
        forward_covs.append(ukf.P.copy())
        
    forward_states = np.array(forward_states)
    
    # 3. Run Smoother (Backward Pass)
    uks = UnscentedKalmanSmoother(ukf)
    smoothed_states, _ = uks.smooth(forward_states, forward_covs, dts)
    
    # 4. Compare RMSE
    # forward_states has N+1 elements (includes initial), true_states has N
    # We compare the first N elements
    n = len(true_states)
    filter_error = np.linalg.norm(forward_states[:n, :2] - true_states[:, :2], axis=1)
    smooth_error = np.linalg.norm(smoothed_states[:n, :2] - true_states[:, :2], axis=1)
    
    filter_rmse = np.sqrt(np.mean(filter_error**2))
    smooth_rmse = np.sqrt(np.mean(smooth_error**2))
    
    print(f"Filter RMSE:   {filter_rmse:.4f} m")
    print(f"Smoother RMSE: {smooth_rmse:.4f} m")
    print(f"Improvement:   {(filter_rmse - smooth_rmse)/filter_rmse * 100:.2f}%")
    
    if smooth_rmse < filter_rmse:
        print("SUCCESS: Smoother improved estimation accuracy.")
    else:
        print("FAILURE: Smoother did not improve accuracy.")

if __name__ == "__main__":
    run_verification()
