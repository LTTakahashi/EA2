import numpy as np
# import matplotlib.pyplot as plt
from casas_ssm.models.process_model import OrnsteinUhlenbeckModel, ProcessModelConfig
from casas_ssm.models.observation_model import BinarySensorLikelihood, SensorConfig
from casas_ssm.models.ukf import UnscentedKalmanFilter

def generate_synthetic_data(duration=60, dt=0.5):
    """Generates a synthetic circular trajectory."""
    t = np.arange(0, duration, dt)
    # Circle path
    x = 5 + 3 * np.cos(0.2 * t)
    y = 5 + 3 * np.sin(0.2 * t)
    vx = -0.6 * np.sin(0.2 * t)
    vy = 0.6 * np.cos(0.2 * t)
    
    states = np.stack([x, y, vx, vy], axis=1)
    return t, states

def run_verification():
    print("Initializing UKF Verification...")
    
    # 1. Setup Environment
    # Create a grid of sensors
    sensors = {}
    for i in range(10):
        for j in range(10):
            sid = f"S_{i}_{j}"
            sensors[sid] = SensorConfig(sid, np.array([i, j]), radius=2.5) 
            
    obs_model = BinarySensorLikelihood(sensors)
    proc_config = ProcessModelConfig(dt=0.5, theta=0.1, sigma=1.0, mu=np.array([5.0, 5.0, 0.0, 0.0]))
    proc_model = OrnsteinUhlenbeckModel(proc_config)
    
    # 2. Generate Data
    t, true_states = generate_synthetic_data()
    
    # 3. Initialize Filter
    ukf = UnscentedKalmanFilter(
        proc_model, 
        obs_model, 
        initial_state=true_states[0], 
        initial_cov=np.eye(4) * 2.0,
        alpha=1.0, # Spread sigma points
        beta=2.0,
        kappa=0.0
    )
    
    est_states = []
    
    print(f"Running simulation for {len(t)} steps...")
    
    # 4. Run Loop
    for i in range(len(t)):
        dt = 0.5
        true_pos = true_states[i, :2]
        
        # Prediction
        ukf.predict(dt)
        
        # Simulate Observations
        # Check which sensors fire (probabilistically)
        fired_sensors = []
        for sid, sensor in sensors.items():
            dist = np.linalg.norm(true_pos - sensor.location)
            prob = np.exp(-dist**2 / (2 * sensor.radius**2))
            if np.random.random() < prob:
                fired_sensors.append(sid)
        
        # Update
        # print(f"Step {i}: {len(fired_sensors)} sensors fired")
        for sid in fired_sensors:
            ukf.update(sid, measurement=1.0)
            
        est_states.append(ukf.x.copy())
        
    est_states = np.array(est_states)
    
    # 5. Compute Error
    pos_error = np.linalg.norm(est_states[:, :2] - true_states[:, :2], axis=1)
    rmse = np.sqrt(np.mean(pos_error**2))
    
    print(f"Tracking RMSE: {rmse:.4f} meters")
    
    if rmse < 2.5:
        print("SUCCESS: UKF tracking error is within acceptable bounds (< 2.5m).")
    else:
        print("FAILURE: UKF tracking error is too high.")

if __name__ == "__main__":
    run_verification()
