import pandas as pd
from sklearn.datasets import load_wine
wine = load_wine()
# Create DataFrame with features
df = pd.DataFrame(wine.data, columns=wine.feature_names)

# Add target column (cultivar)
df['cultivar'] = wine.target
print(df.head())   # Show first 5 rows
print(df.info())   # Show dataset info
