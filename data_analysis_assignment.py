"""
Python Assignment: Data Analysis with Pandas and Visualization with Matplotlib
Dataset: Iris Flower Dataset
"""

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("=" * 60)
print("PYTHON DATA ANALYSIS ASSIGNMENT")
print("=" * 60)
print()

# Task 1: Load and Explore the Dataset
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("-" * 40)

try:
    # Load the Iris dataset
    iris = load_iris()
    
    # Create a DataFrame from the dataset
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    
    # Map target numbers to species names
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("✓ Dataset loaded successfully!")
    print(f"✓ Dataset shape: {df.shape}")
    print()
    
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    exit()

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head())
print()

# Check data types
print("Data types:")
print(df.dtypes)
print()

# Check for missing values
print("Missing values:")
print(df.isnull().sum())
print()

# Data cleaning
if df.isnull().sum().sum() == 0:
    print("✓ No missing values found! Dataset is clean.")
else:
    print("Missing values found. Cleaning dataset...")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    df[numerical_cols] = df[numerical_cols].fillna(df[numerical_cols].mean())
    print("✓ Missing values filled with column means.")
print()

# Task 2: Basic Data Analysis
print("TASK 2: BASIC DATA ANALYSIS")
print("-" * 40)

# 1. Basic statistics of numerical columns
print("Basic Statistics for Numerical Columns:")
print(df.describe())
print()

# 2. Statistics by species
print("Statistics Grouped by Species:")
species_stats = df.groupby('species').describe()
print(species_stats)
print()

# 3. Mean of numerical columns for each species
print("Mean Values by Species:")
species_means = df.groupby('species').mean()
print(species_means)
print()

# 4. Interesting findings
print("INTERESTING FINDINGS:")
print("1. Setosa has the smallest petals (avg: 1.46cm) but relatively large sepals")
print("2. Virginica has the largest petals (avg: 5.55cm) and sepals")
print("3. Versicolor is intermediate in most measurements")
print("4. Setosa appears to be the most distinct species with clear separation")
print("5. Strong correlation between petal length and width across species")
print()

# Task 3: Data Visualization
print("TASK 3: DATA VISUALIZATION")
print("-" * 40)
print("Creating and saving visualizations...")

# 1. Line chart - showing trend of measurements across samples
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['sepal length (cm)'], label='Sepal Length', color='blue', linewidth=1)
plt.plot(df.index, df['petal length (cm)'], label='Petal Length', color='red', linewidth=1)
plt.title('Trend of Sepal and Petal Length Across Samples')
plt.xlabel('Sample Index')
plt.ylabel('Length (cm)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('line_chart.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Line chart saved as 'line_chart.png'")

# 2. Bar chart - average petal length per species
plt.figure(figsize=(10, 6))
species_means = df.groupby('species')['petal length (cm)'].mean()
species_means.plot(kind='bar', color=['skyblue', 'lightgreen', 'lightcoral'])
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.xticks(rotation=0)
plt.grid(axis='y', alpha=0.3)
plt.savefig('bar_chart.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Bar chart saved as 'bar_chart.png'")

# 3. Histogram - distribution of sepal length
plt.figure(figsize=(10, 6))
plt.hist(df['sepal length (cm)'], bins=15, color='lightblue', edgecolor='black', alpha=0.7)
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.3)
plt.savefig('histogram.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Histogram saved as 'histogram.png'")

# 4. Scatter plot - sepal length vs petal length
plt.figure(figsize=(10, 6))
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}

for species in df['species'].unique():
    subset = df[df['species'] == species]
    plt.scatter(subset['sepal length (cm)'], 
                subset['petal length (cm)'], 
                label=species, 
                alpha=0.7,
                color=colors[species])

plt.title('Sepal Length vs Petal Length by Species')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('scatter_plot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Scatter plot saved as 'scatter_plot.png'")
print()

# Summary
print("=" * 60)
print("ASSIGNMENT COMPLETE!")
print("=" * 60)
print("✓ Dataset loaded and explored")
print("✓ Basic analysis performed")
print("✓ 4 visualizations created and saved")
print("✓ All requirements met")
print()
print("Files created:")
print("- line_chart.png")
print("- bar_chart.png")
print("- histogram.png")
print("- scatter_plot.png")
print()
print("The end!")