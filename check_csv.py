import pandas as pd

df = pd.read_csv(
    r"Smart_Irrigation_Preprocessing\data\processed\irrigation_labels_clean.csv"
)
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())