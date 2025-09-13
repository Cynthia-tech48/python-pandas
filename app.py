import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (8,5)

# Load Iris dataset
try:
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("First 5 rows:")
    display(df.head())

    print("\nData types and info:")
    df.info()

    print("\nMissing values per column:")
    print(df.isnull().sum())

except FileNotFoundError:
    print("Error: Dataset file not found.")
except Exception as e:
    print(f"An error occurred: {e}")

# Basic statistics
print("\nStatistical summary:")
display(df.describe())

# Group by species
print("\nAverage measurements per species:")
species_group = df.groupby('species').mean()
display(species_group)

# Line chart
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], color='blue', marker='o', linestyle='-')
plt.title("Trend of Sepal Length across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# Bar chart
species_group['petal length (cm)'].plot(kind='bar', color=['red','green','blue'])
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# Histogram
plt.hist(df['sepal width (cm)'], bins=15, color='purple', edgecolor='black')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# Scatter plot
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='Set1', s=100)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title='Species')
plt.show()

# Observations
print("""
Observations:
1. Setosa species has smaller petal lengths compared to Versicolor and Virginica.
2. Positive correlation between sepal length and petal length.
3. Sepal width distribution mostly between 2.5 cm and 4.0 cm.
4. Line chart shows variability in sepal length across samples.
""")
