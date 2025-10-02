import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ================== SETTINGS ================== #
MODEL_FILE = 'xwoba_model_calibrated.pkl'
DATA_FILE = 'clean2025master.csv'
MIN_PA = 20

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

# Calculate wOBA and xwOBA for entire season
print("Calculating wOBA and xwOBA for entire season...")
season_results = calculate_woba_xwoba(data, model, features, woba_weights, num_to_label)

# Get player summaries for entire season
season_summary = season_results.groupby('Batter').agg({
    'woba': 'mean',
    'xwoba': 'mean',
    'Batter': 'count'
}).rename(columns={'Batter': 'PA'}).reset_index()

# Filter for players with minimum PA
season_filtered = season_summary[season_summary['PA'] >= MIN_PA]

print(f"Players with {MIN_PA}+ PA: {len(season_filtered)}")

# ================== CORRELATION ANALYSIS ================== #
print("Calculating correlation...")

# Season-long wOBA vs xwOBA correlation
corr, p_value = stats.pearsonr(season_filtered['xwoba'], season_filtered['woba'])
print(f"Season-long wOBA vs xwOBA correlation: {corr:.3f} (p={p_value:.3f})")

# ================== CREATE CHART ================== #
print("Creating chart...")

# Set up the plotting style
plt.style.use('default')
fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# Scatter plot: xwOBA on x-axis, wOBA on y-axis
ax.scatter(season_filtered['xwoba'], season_filtered['woba'], alpha=0.6, s=50)

# Add perfect prediction line
ax.plot([0, 1.5], [0, 1.5], 'r--', alpha=0.5, label='Perfect Prediction')

# Add trend line
z = np.polyfit(season_filtered['xwoba'], season_filtered['woba'], 1)
p = np.poly1d(z)
ax.plot(season_filtered['xwoba'], p(season_filtered['xwoba']), "b--", alpha=0.8, label=f'Trend Line (r={corr:.3f})')

ax.set_xlabel('Season xwOBA')
ax.set_ylabel('Season wOBA')
ax.set_title(f'Season-long wOBA vs xwOBA Correlation\nCorrelation: {corr:.3f} (p={p_value:.3f})\nPlayers with {MIN_PA}+ PA: {len(season_filtered)}')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('xwoba_season_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

# ================== SUMMARY STATISTICS ================== #
print("\n" + "="*50)
print("SEASON CORRELATION SUMMARY")
print("="*50)
print(f"Total players analyzed: {len(season_filtered)}")
print(f"Minimum PA: {MIN_PA}")
print(f"Season-long wOBA vs xwOBA correlation: {corr:.3f}")
print(f"P-value: {p_value:.3f}")

# Additional statistics
print(f"\nSeason Statistics:")
print(f"Mean wOBA: {season_filtered['woba'].mean():.3f}")
print(f"Mean xwOBA: {season_filtered['xwoba'].mean():.3f}")
print(f"wOBA Std Dev: {season_filtered['woba'].std():.3f}")
print(f"xwOBA Std Dev: {season_filtered['xwoba'].std():.3f}")

# Save detailed results
season_filtered.to_csv('season_correlation_results.csv', index=False)
print(f"\nDetailed results saved to 'season_correlation_results.csv'")
print(f"Chart saved to 'xwoba_season_correlation.png'") 