import pandas as pd

path = r"Smart_Irrigation_Preprocessing\data\processed\weather_soil_delta_multi_clean.csv"

df = pd.read_csv(path)

locations = (
    df.groupby("location")
    .agg(
        latitude=("latitude", "first"),
        longitude=("longitude", "first"),
        latitude_count=("latitude", "nunique"),
        longitude_count=("longitude", "nunique")
    )
    .reset_index()
)

print(locations.to_string(index=False))