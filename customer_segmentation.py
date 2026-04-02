import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("customer_data.csv")

# Rename columns for business meaning
df = df.rename(columns={
    "total_bill": "income",
    "tip": "spending_score"
})

# Select features
X = df[['income', 'spending_score']]

# Apply KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
df['cluster'] = kmeans.fit_predict(X)

# Save results
df.to_csv("segmented_customers.csv", index=False)

# Plot clusters
plt.figure(figsize=(8,6))
plt.scatter(X['income'], X['spending_score'], c=df['cluster'])
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation")

plt.savefig("clusters.png")
plt.close()

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("elbow.png")
plt.close()

plt.figure(figsize=(8,6))

for i in range(5):
    plt.scatter(
        X[df['cluster'] == i]['income'],
        X[df['cluster'] == i]['spending_score'],
        label=f'Cluster {i}'
    )

plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=200,
    marker='X',
    label='Centroids'
)

plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation (K-Means)")
plt.legend()

plt.savefig("clusters.png")
plt.close()

summary = df.groupby('cluster')[['income','spending_score']].mean()
summary.to_csv("cluster_summary.csv")