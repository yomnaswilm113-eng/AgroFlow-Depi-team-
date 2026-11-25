import pandas as pd

path = r"Smart_Irrigation_Preprocessing\data\processed\irrigation_labels_clean.csv"

df = pd.read_csv(path)

print("Columns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())