# ----------------------------------------
# Task 1: Load and Explore the Dataset
# ----------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("[OK] Dataset loaded successfully!\n")
except FileNotFoundError:
    print("[ERROR] File not found. Please check the dataset path.")
except Exception as e:
    print("[ERROR] An error occurred:", e)

# Display first few rows
print("First 5 rows of dataset:")
print(df.head())

# Check dataset structure
print("\nDataset info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Cleaning (in case of missing values - here Iris has none)
df = df.dropna()

# ----------------------------------------
# Task 2: Basic Data Analysis
# ----------------------------------------

# Basic statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Grouping by species (target column)
grouped = df.groupby("target").mean()
print("\nMean values by species:")
print(grouped)

# Observations
print("\nObservations:")
print("- Iris-setosa tends to have smaller petal length & width.")
print("- Iris-virginica generally has the largest measurements.")
print("- Sepal length is not as discriminative between species as petal length/width.")

# ----------------------------------------
# Task 3: Data Visualization
# ----------------------------------------

plt.style.use("seaborn-v0_8")

# 1. Line Chart (just an example trend using sepal length across rows)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart (average petal length by species)
plt.figure(figsize=(7,5))
sns.barplot(x="target", y="petal length (cm)", data=df, ci=None)
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Avg Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(7,5))
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (relationship between sepal length & petal length)
plt.figure(figsize=(7,5))
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["target"], cmap="viridis")
plt.title("Scatter Plot: Sepal vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species")
plt.show()
