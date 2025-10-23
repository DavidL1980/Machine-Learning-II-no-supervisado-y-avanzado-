import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


#==================Carga de datos==================
df = pd.read_csv('C:/Users/David/Documents/Cursos/Temario_especializacion_ciencia_de_datos/6-Machine Learning II (no supervisado y avanzado)/Mall_Customers.csv')
print(df.head())

print("Shape:", df.shape)
print(df.columns)
# Usamos las dos columnas clásicas:
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# ---------- 2. Escalado ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 3. k-distance plot (para escoger eps) ----------
# regla práctica: k = MinPts - 1. Si MinPts=5 => k=4
min_pts = 5
k = min_pts - 1

nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
distances, indices = nbrs.kneighbors(X_scaled)
# distances[:, k-1] es la distancia al k-ésimo vecino
k_distances = np.sort(distances[:, k-1])

plt.figure(figsize=(8,4))
plt.plot(k_distances)
plt.ylabel(f"Distancia al {k}-ésimo vecino")
plt.xlabel("Puntos ordenados por distancia")
plt.title(f"k-distance plot (k={k}) — busca el codo para eps")
plt.grid(True)
plt.savefig("k_distance_plot.png", dpi=150)
plt.show()

# Observa el gráfico y elige eps (por ejemplo eps ≈ valor en el "codo")
# A modo de ejemplo, probaremos varios eps y veremos resultados:
eps_values = [0.3, 0.4, 0.5, 0.6]  # en escala estandarizada
results = []

for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=min_pts, metric='euclidean')
    labels = db.fit_predict(X_scaled)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    # silhouette solo si hay 2+ clusters (ignora ruido)
    sil = None
    if n_clusters >= 2:
        try:
            mask = labels != -1  # opcional: calcular silhouette sólo para puntos no-ruido
            sil = silhouette_score(X_scaled[mask], labels[mask])
        except Exception:
            sil = None
    results.append((eps, n_clusters, n_noise, sil))
    print(f"eps={eps:.2f} -> clusters={n_clusters}, noise={n_noise}, silhouette={sil}")



# ---------- 4. Elegir eps final y ajustar ----------
eps_chosen = 0.5  # cambia según lo que veas en el k-distance plot
db = DBSCAN(eps=eps_chosen, min_samples=min_pts, metric='euclidean')
labels = db.fit_predict(X_scaled)
df['DBSCAN_label'] = labels

# Conteo por etiqueta
print("\nConteo por etiqueta (DBSCAN):")
print(df['DBSCAN_label'].value_counts().sort_index())

# Centroides aproximados de clusters (ignorar label -1)
clusters = [lab for lab in set(labels) if lab != -1]

centroids = {}
for c in clusters:
    mask = df['DBSCAN_label'] == c
    centroids[c] = df.loc[mask, ['Annual Income (k$)', 'Spending Score (1-100)']].mean().values
    print(f"Cluster {c} centroid (orig scale): {centroids[c]}")

# ---------- 5. Visualización ----------
plt.figure(figsize=(8,6))
palette = sns.color_palette("deep", len(clusters))
for i, c in enumerate(clusters):
    mask = df['DBSCAN_label'] == c
    plt.scatter(df.loc[mask,'Annual Income (k$)'], df.loc[mask,'Spending Score (1-100)'],
                s=50, label=f'Cluster {c}', alpha=0.7)
# plot noise
mask_noise = df['DBSCAN_label'] == -1
if mask_noise.any():
    plt.scatter(df.loc[mask_noise,'Annual Income (k$)'], df.loc[mask_noise,'Spending Score (1-100)'],
                s=30, color='k', marker='x', label='Noise (-1)')

# centroides
for c, cen in centroids.items():
    plt.scatter(cen[0], cen[1], marker='X', s=200, edgecolor='w')

plt.title(f"DBSCAN (eps={eps_chosen}, min_samples={min_pts})")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.grid(True)
plt.savefig("dbscan_clusters.png", dpi=150)
plt.show()