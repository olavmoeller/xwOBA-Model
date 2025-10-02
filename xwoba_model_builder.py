import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib


# Importing the data, which is 2023 and 2024 merged
data = pd.read_csv('Merged.csv')

# Training is just on balls in play, with a known result
BIP = data[data['PitchCall'] == 'InPlay']
BIP = BIP[BIP['PlayResult'] != 'Undefined']

# Define a 'Total Bases' column to define batted ball outcomes
conditions_tb = [(BIP['PlayResult']=='Single'),
                 (BIP['PlayResult']=='Double'),
                 (BIP['PlayResult']=='Triple'),
                 (BIP['PlayResult']=='HomeRun')]

# Assign 'Total Bases' value to each condition
choices_tb = [1,
              2,
              3,
              4]

# Assign Total Base Value to batted ball events. 0 for all field outs
BIP['tb'] = np.select(conditions_tb, choices_tb, default=0)

# Defining features and target of prediction
features = ['ExitSpeed', 'Angle']
target = 'tb'

# Making sure anything with errors in exitvelo/angle is dropped
BIP_Train = BIP.dropna(subset=features+[target])

# Define feature data and target data as X and y
X = BIP_Train[features]
y = BIP_Train[target]

## Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions on the testing data
y_pred = model.predict(X_test)

# Evaluate the performance of the model
classification_rep = classification_report(y_test, y_pred, zero_division=1)

# Print the results
print("\nClassification Report:\n", classification_rep)

# Save the trained model to a file
joblib.dump(model, 'xwoba_model.pkl')