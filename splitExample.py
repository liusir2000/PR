# -*- coding: utf-8 -*-
"""
Created on Wed Apr 16 16:02:01 2025

@author: liudo
"""

import pandas as pd
from sklearn.model_selection import train_test_split

# Read data file
df = pd.read_csv('examples.csv')  # Replace with your actual file path

# Set test set ratio (e.g., 30%)
test_size = 0.3  

# Randomly split the dataset (set random_state for reproducibility)
train_df, test_df = train_test_split(
    df, 
    test_size=test_size, 
    random_state=42, 
    stratify=df['WMItypeCode'] 
)

# Save the split datasets
train_df.to_csv('train_set.csv', index=False)
test_df.to_csv('test_set.csv', index=False)

print(f"Training set samples: {len(train_df)}")
print(f"Test set samples: {len(test_df)}")
print("Splitting completed. Saved as train_set.csv and test_set.csv")