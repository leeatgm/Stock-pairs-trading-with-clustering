import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load Excel and set the date column as index
df = pd.read_excel('dataset/retail_prices.xlsx')
df.set_index('Trddt', inplace=True)

# Calculate daily returns, drop nan
returns = df.pct_change().dropna()

# Transpose so each stock is a row
data = returns.T

# Scale the data
scaler = StandardScaler()
X = scaler.fit_transform(data)

# Determine optimal k using elbow and silhouette
inertias = []
sil_scores = []
k_values = range(2, 11)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels))

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(k_values, inertias, marker='o')
plt.title('Elbow Method')
plt.xlabel('k')
plt.ylabel('Inertia')

plt.subplot(1,2,2)
plt.plot(k_values, sil_scores, marker='o', color='red')
plt.title('Silhouette Scores')
plt.xlabel('k')
plt.ylabel('Score')

plt.tight_layout()


best_k = k_values[np.argmax(sil_scores)]
print("Best k:", best_k)

# kmeans clustering (adjust the k for each sector)
final_km = KMeans(n_clusters=7, random_state=42)
final_labels = final_km.fit_predict(X)


assignments = pd.DataFrame({'Stock': data.index, 'Cluster': final_labels})

# Print the stocks in each cluster
clustered_stocks = assignments.groupby('Cluster')['Stock'].apply(list)
for cluster_id, stocks in clustered_stocks.items():
    print(f"Cluster {cluster_id}: {stocks}")

# Reduce dimensions to 2D for visualization
pca = PCA(n_components=2, random_state=42)
pca_data = pca.fit_transform(X)

# Plot 2D scatter using PCA
plt.figure(figsize=(7, 5))
plt.scatter(pca_data[:, 0], pca_data[:, 1], c=final_labels, cmap='rainbow')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('K-Means Clusters')
plt.colorbar(label='Cluster')

plt.show()