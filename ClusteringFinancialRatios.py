import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Read the CSV file
df = pd.read_csv('dataset/winsorized_financial_ratio 5%.csv', dtype={'Stkcd': str})

# Define the list of stock codes to investigate
selected_stock_codes = []  # or set to [] to analyze all stocks

# Filter the dataframe only if the list is not empty
if selected_stock_codes:
    df = df[df['Stkcd'].isin(selected_stock_codes)]

# Select financial ratio features
features = ['F100103C','F100203C','F100303C','F100401A']
X = df[features]

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Evaluate different k values using the Elbow method and silhouette scores
ks = range(2, 20)
inertias = []
silhouette_scores = []

for k in ks:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    sil_score = silhouette_score(X_scaled, kmeans.labels_)
    silhouette_scores.append(sil_score)

# Plot Elbow method and silhouette scores side by side with tight layout
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.plot(ks, inertias, marker='o')
ax1.set_xlabel('Number of clusters (k)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method For Optimal k')
ax2.plot(ks, silhouette_scores, marker='o')
ax2.set_xlabel('Number of clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Scores For Different k')
plt.tight_layout()

# KMeans clustering
kmeans = KMeans(n_clusters=7
                , random_state=42)
df['cluster'] = kmeans.fit_predict(X_scaled)

# Reduce dimensions to 2 using PCA for visualization
pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

# Plot the companies on the first two principal components, colored by their cluster
plt.figure(figsize=(8, 6))
scatter = plt.scatter(components[:, 0], components[:, 1], c=df['cluster'], cmap='rainbow')
plt.title('KMeans Clusters')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, label='Cluster')
plt.tight_layout()

# Print the stock codes for each cluster
clusters = df.groupby('cluster')['Stkcd'].unique()
print("Cluster stock codes:")
for cluster, stkcds in clusters.items():
    print(f"Cluster {cluster}: {list(stkcds)}")

plt.show()
