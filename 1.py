import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# Load California Housing Dataset
df = fetch_california_housing(as_frame=True).frame

# Histograms for all numerical features
df.hist(figsize=(10,8), bins=20)
plt.suptitle("Histograms")
plt.show()

# Box Plots for all numerical features
for col in df.columns:
    plt.figure(figsize=(4,2))
    sns.boxplot(x=df[col])
    plt.title(col)
    plt.show()

# Outlier Detection using IQR
print("Outlier Count")

for col in df.columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    count = ((df[col] < lower) | (df[col] > upper)).sum()

    print(col, ":", count)