import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/customer_data.csv")

print("First 5 Records:")
print(df.head())

# Select features
X = df[['AnnualIncome', 'SpendingScore']]

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Elbow Method
# -----------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("images/elbow_method.png")
plt.show()

# -----------------------------
# K-Means Clustering
# -----------------------------
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataset
df["Cluster"] = clusters

print("\nDataset with Cluster Labels:")
print(df.head())

# -----------------------------
# Visualize Clusters
# -----------------------------
plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    df["AnnualIncome"],
    df["SpendingScore"],
    c=df["Cluster"]
)

plt.title("Customer Segments")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.savefig("images/customer_clusters.png")
plt.show()

# -----------------------------
# Cluster Summary
# -----------------------------
summary = df.groupby("Cluster").mean()

print("\nCluster Summary:")
print(summary)
