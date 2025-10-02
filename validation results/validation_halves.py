import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ================== SETTINGS ================== #
MODEL_FILE = 'xwoba_model_calibrated.pkl'
DATA_FILE = 'clean2025master.csv'
MIN_PA_PER_HALF = 100

# ================== LOAD DATA AND MODEL ================== #
print("Loading model and data...")
model = joblib.load(MODEL_FILE)
data = pd.read_csv(DATA_FILE)

features = ['ExitSpeed', 'Angle']
hit_results = ['Single', 'Double', 'Triple', 'HomeRun']

# ================== DATA PROCESSING FUNCTIONS ================== #
def get_result(row):
    """Determine the result of each plate appearance"""
    if row['PitchCall'] == 'HitByPitch':
        return 'HitByPitch'
    elif row['KorBB'] == 'Walk':
        return 'Walk'
    elif row['KorBB'] == 'Strikeout':
        return 'Out'
    elif row['PitchCall'] == 'InPlay':
        if row['PlayResult'] in hit_results:
            return row['PlayResult']
        else:
            return 'Out'
    else:
        return None

def calculate_woba_xwoba(data_subset, model, features, woba_weights, num_to_label):
    """Calculate wOBA and xwOBA for a given data subset"""
    # Get final pitch of each PA
    data_subset = data_subset.sort_values(['GameID', 'Inning', 'Top/Bottom', 'PAofInning', 'PitchofPA'])
    final_pitches = data_subset.groupby(['GameID', 'Inning', 'Top/Bottom', 'PAofInning']).tail(1).copy()
    final_pitches = final_pitches[final_pitches['Result'].notnull()]
    
    # Calculate wOBA
    final_pitches['woba'] = final_pitches['Result'].map(woba_weights)
    
    # Calculate xwOBA
    bip_mask = final_pitches['PitchCall'] == 'InPlay'
    probabilities = model.predict_proba(final_pitches.loc[bip_mask, features])
    woba_weights_list = [woba_weights[num_to_label[c]] for c in model.classes_]
    xwoba_bip = np.sum(probabilities * woba_weights_list, axis=1)
    
    final_pitches.loc[bip_mask, 'xwoba'] = xwoba_bip
    final_pitches.loc[~bip_mask, 'xwoba'] = final_pitches.loc[~bip_mask, 'Result'].map(woba_weights)
    
    return final_pitches

# ================== MAIN VALIDATION ================== #
print("Processing data...")

# Add result column
data['Result'] = data.apply(get_result, axis=1)

# Define wOBA weights
woba_weights = {
    'Out': 0.000, 'Single': 0.890, 'Double': 1.270,
    'Triple': 1.620, 'HomeRun': 2.100, 'HitByPitch': 0.720, 'Walk': 0.690
}

num_to_label = {0: 'Out', 1: 'Single', 2: 'Double', 3: 'Triple', 4: 'HomeRun'}

# Sort by date to ensure proper temporal split
# Assuming there's a date column, if not we'll use GameID order
if 'Date' in data.columns:
    data = data.sort_values('Date')
else:
    data = data.sort_values('GameID')

# Split data into first and second halves
total_games = data['GameID'].nunique()
midpoint = total_games // 2
first_half_games = data['GameID'].unique()[:midpoint]
second_half_games = data['GameID'].unique()[midpoint:]

first_half_data = data[data['GameID'].isin(first_half_games)].copy()
second_half_data = data[data['GameID'].isin(second_half_games)].copy()

print(f"First half: {len(first_half_games)} games, {len(first_half_data)} records")
print(f"Second half: {len(second_half_games)} games, {len(second_half_data)} records")

# Calculate wOBA and xwOBA for each half
print("Calculating wOBA and xwOBA for first half...")
first_half_results = calculate_woba_xwoba(first_half_data, model, features, woba_weights, num_to_label)

print("Calculating wOBA and xwOBA for second half...")
second_half_results = calculate_woba_xwoba(second_half_data, model, features, woba_weights, num_to_label)

# Get player summaries for each half
first_half_summary = first_half_results.groupby('Batter').agg({
    'woba': 'mean',
    'xwoba': 'mean',
    'Batter': 'count'
}).rename(columns={'Batter': 'PA'}).reset_index()

second_half_summary = second_half_results.groupby('Batter').agg({
    'woba': 'mean',
    'xwoba': 'mean',
    'Batter': 'count'
}).rename(columns={'Batter': 'PA'}).reset_index()

# Filter for players with minimum PA in both halves
first_half_filtered = first_half_summary[first_half_summary['PA'] >= MIN_PA_PER_HALF]
second_half_filtered = second_half_summary[second_half_summary['PA'] >= MIN_PA_PER_HALF]

# Merge the two halves
validation_data = pd.merge(
    first_half_filtered, 
    second_half_filtered, 
    on='Batter', 
    suffixes=('_first', '_second')
)

print(f"Players with {MIN_PA_PER_HALF}+ PA in both halves: {len(validation_data)}")

# ================== CORRELATION ANALYSIS ================== #
print("Calculating correlations...")

# xwOBA correlation
xwoba_corr, xwoba_p = stats.pearsonr(validation_data['xwoba_first'], validation_data['woba_second'])
print(f"xwOBA correlation: {xwoba_corr:.3f} (p={xwoba_p:.3f})")

# wOBA correlation
woba_corr, woba_p = stats.pearsonr(validation_data['woba_first'], validation_data['woba_second'])
print(f"wOBA correlation: {woba_corr:.3f} (p={woba_p:.3f})")

# ================== CREATE CHARTS ================== #
print("Creating charts...")

# Set up the plotting style
plt.style.use('default')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Chart 1: First half xwOBA vs Second half wOBA
ax1.scatter(validation_data['xwoba_first'], validation_data['woba_second'], alpha=0.6, s=50)
ax1.plot([0, 1.5], [0, 1.5], 'r--', alpha=0.5, label='Perfect Prediction')

# Add trend line
z = np.polyfit(validation_data['xwoba_first'], validation_data['woba_second'], 1)
p = np.poly1d(z)
ax1.plot(validation_data['xwoba_first'], p(validation_data['xwoba_first']), "b--", alpha=0.8, label=f'Trend Line (r={xwoba_corr:.3f})')

ax1.set_xlabel('First Half xwOBA')
ax1.set_ylabel('Second Half wOBA')
ax1.set_title(f'xwOBA Predictive Performance\nCorrelation: {xwoba_corr:.3f} (p={xwoba_p:.3f})')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Chart 2: First half wOBA vs Second half wOBA
ax2.scatter(validation_data['woba_first'], validation_data['woba_second'], alpha=0.6, s=50)
ax2.plot([0, 1.5], [0, 1.5], 'r--', alpha=0.5, label='Perfect Prediction')

# Add trend line
z = np.polyfit(validation_data['woba_first'], validation_data['woba_second'], 1)
p = np.poly1d(z)
ax2.plot(validation_data['woba_first'], p(validation_data['woba_first']), "b--", alpha=0.8, label=f'Trend Line (r={woba_corr:.3f})')

ax2.set_xlabel('First Half wOBA')
ax2.set_ylabel('Second Half wOBA')
ax2.set_title(f'wOBA Stability\nCorrelation: {woba_corr:.3f} (p={woba_p:.3f})')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('xwoba_validation_results.png', dpi=300, bbox_inches='tight')
plt.show()

# ================== SUMMARY STATISTICS ================== #
print("\n" + "="*50)
print("VALIDATION SUMMARY")
print("="*50)
print(f"Total players analyzed: {len(validation_data)}")
print(f"Minimum PA per half: {MIN_PA_PER_HALF}")
print(f"xwOBA predictive correlation: {xwoba_corr:.3f}")
print(f"wOBA stability correlation: {woba_corr:.3f}")
print(f"xwOBA improvement over wOBA: {xwoba_corr - woba_corr:.3f}")

# Save detailed results
validation_data.to_csv('validation_results.csv', index=False)
print(f"\nDetailed results saved to 'validation_results.csv'")
print(f"Charts saved to 'xwoba_validation_results.png'")
