from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from pathlib import Path

stations_school = pd.read_csv("data/integrated/school_station_comparison.csv", encoding="utf-8-sig")

project_dir = Path(__file__).resolve().parent
selected_year = 2025
schools_year = stations_school[stations_school["year"]== selected_year].copy()

distance_groups = [0, 250, 500, 750, 1000, float("inf")]
distance_labels = ["0-250m", "250-500m", "500-750m", "750-1000m", ">1000m"]

schools_year["distance_groups"] = pd.cut(
    schools_year["distance_to_nearest_station_m"],
    bins=distance_groups,
    labels=distance_labels,
    include_lowest=True )

plt.figure(figsize=(10,6))
sns.countplot( data=schools_year,
              x= "distance_groups",
              order=distance_labels)

plt.title(f"Number of schools by distance to nearest metro ({selected_year})")

plt.xlabel("Distance to nearest subway station")
plt.ylabel("Number of schools in that distance")

closest_schools = schools_year.sort_values(
    by="distance_to_nearest_station_m",
    ascending=True
).head(5)

print("5 Closest Schools to a Subway Station (2025):")

print(closest_schools[[
    "school_name",
    "distance_to_nearest_station_m"
]])

plt.savefig(project_dir / "nearest-furthest-school.png", dpi=300)
plt.show()
