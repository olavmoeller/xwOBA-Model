import joblib
import numpy as np

ev = 85
la = 59

# Load model once
model = joblib.load('xwoba_model_calibrated.pkl')

# Class to label map
num_to_label = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}

# wOBA weights (same as leaderboard script)
woba_weights = {
    'Out': 0.000,
    'Single': 0.890,
    'Double': 1.270,
    'Triple': 1.620,
    'HomeRun': 2.100
}

# Precompute weights list (aligned with model.classes_)
weights_list = [woba_weights[num_to_label[c]] for c in model.classes_]

def calculate_xwoba(exit_velocity, launch_angle):
    """Calculate xwOBA given exit velocity and launch angle."""
    features = np.array([[exit_velocity, launch_angle]])
    probs = model.predict_proba(features)[0]
    xwoba = np.dot(probs, weights_list)
    return xwoba, dict(zip([num_to_label[c] for c in model.classes_], probs))


xwoba_value, probs = calculate_xwoba(ev, la)
print(f"xwOBAcon: {xwoba_value:.3f}")
print("Probabilities by outcome:")
for outcome, prob in probs.items():
    print(f"  {outcome}: {prob:.3%}")
