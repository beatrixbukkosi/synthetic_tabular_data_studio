from ucimlrepo import fetch_ucirepo 
import pandas as pd

# 1. Download the data (ID 2 = Adult dataset)
print("Downloading data...")
adult = fetch_ucirepo(id=2) 

# 2. Extract features (X) and target variable (y)
X = adult.data.features 
y = adult.data.targets 

# 3. Combine into a single DataFrame
df = pd.concat([X, y], axis=1)

# 4. Basic data cleaning (handling missing values, dropping unnecessary columns if needed)
df = df.dropna()

print(f"Dataset size: {df.shape}")
print(df.head())

# 5. Save the data for later modeling
df.to_csv("adult_dataset_clean.csv", index=False)
print("Dataset successfully saved: adult_dataset_clean.csv")