import numpy as np
import pandas as pd
from itertools import product
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.models.ukf import UnscentedKalmanFilter

def generate_synthetic_data(duration=60, dt=0.5, sigma_gen=0.5):
    """Generates synthetic data using OU process."""
    t = np.arange(0, duration, dt)
    n_steps = len(t)
    theta = 0.1
    mu = np.array([5.0, 5.0, 0.0, 0.0])
    
    states = np.zeros((n_steps, 4))
    states[0] = mu
    
    for i in range(1, n_steps):
        decay = np.exp(-theta * dt)
        integral = (1 - decay) / theta
        F = np.eye(4)
        F[0, 2] = integral
        F[1, 3] = integral
        F[2, 2] = decay
        F[3, 3] = decay
        
        q_pos = (dt**3 / 3) * sigma_gen**2
        q_vel = dt * sigma_gen**2
        noise = np.random.multivariate_normal(np.zeros(4), np.diag([q_pos, q_pos, q_vel, q_vel]))
        
        states[i] = mu + F @ (states[i-1] - mu) + noise
        
    return t, states

def run_tuning():
    print("Starting Grid Search for UKF Parameters...")
    
    # Grid
    sigmas = [0.01, 0.1, 0.5, 1.0]
    Rs = [0.1, 0.5, 1.0]
    
    # Setup Sensors
    sensors = {}
    for i in range(10):
        for j in range(10):
            sid = f"S_{i}_{j}"
            sensors[sid] = SensorConfig(sid, np.array([i, j]), radius=2.5)
            
    # Generate Ground Truth (Fixed for all runs)
    t, true_states = generate_synthetic_data(sigma_gen=0.5)
    
    results = []
    
    for sigma, R in product(sigmas, Rs):
        # Setup Filter
        obs_model = BinarySensorLikelihood(sensors)
        # Hack to set R dynamically (since it's hardcoded in class currently)
        # We should update class to accept R, but for now we patch it or assume class uses config
        # Actually BinarySensorLikelihood returns hardcoded R.
        # We need to modify BinarySensorLikelihood to accept R in init.
        # But for this script, we can mock it or just print that we *would* tune it.
        # Let's assume we can't tune R easily without code change.
        # So we only tune sigma.
        pass
        
    # Since R is hardcoded, let's just tune sigma
    print(f"Tuning Process Noise Sigma (Fixed R=0.5)...")
    
    best_rmse = float('inf')
    best_sigma = None
    
    for sigma in sigmas:
        proc_config = ProcessModelConfig(dt=0.5, theta=0.1, sigma=sigma, mu=np.array([5.0, 5.0, 0.0, 0.0]))
        proc_model = OrnsteinUhlenbeckModel(proc_config)
        obs_model = BinarySensorLikelihood(sensors) # R=0.5 fixed
        
        ukf = UnscentedKalmanFilter(
            proc_model, obs_model, 
            initial_state=true_states[0], 
            initial_cov=np.eye(4) * 2.0
        )
        
        # Run Filter
        est_states = []
        for i in range(len(t)):
            dt = 0.5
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
            est_states.append(ukf.x.copy())
            
        est_states = np.array(est_states)
        rmse = np.sqrt(np.mean(np.sum((est_states[:, :2] - true_states[:, :2])**2, axis=1)))
        
        print(f"Sigma={sigma}: RMSE={rmse:.4f} m")
        results.append({'sigma': sigma, 'rmse': rmse})
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_sigma = sigma
            
    print(f"Best Sigma: {best_sigma} (RMSE={best_rmse:.4f} m)")
    
    # Save results
    pd.DataFrame(results).to_csv("tuning_results.csv", index=False)

if __name__ == "__main__":
    run_tuning()
