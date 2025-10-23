"""
hierarchical_mall.py
Práctica: Clustering Jerárquico (dendrogramas, linkages, cophenetic, corte)
Requisitos:
pip install pandas numpy scipy scikit-learn matplotlib seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import cophenet, linkage, dendrogram, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

sns.set(style="whitegrid")
plt.rcParams['figure.dpi'] = 120

# ---------- 1. Cargar datos ----------
df = pd.read_csv('C:/Users/David/Documents/Cursos/Temario_especializacion_ciencia_de_datos/6-Machine Learning II (no supervisado y avanzado)/Mall_Customers.csv')
print(df.head())
print("Shape:", df.shape)
print(df.columns)

# Seleccionamos features para clustering (ejemplo clásico)
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values

# ---------- 2. Escalado ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 3. Matriz de distancias (pdist) ----------
# Usamos distancia Euclidiana por defecto
Y = pdist(X_scaled, metric='euclidean')  # vector condensado de distancias

# ---------- 4. Probar varios métodos de linkage y dibujar dendrogramas ----------
linkage_methods = ['single', 'complete', 'average', 'ward']
results = {}

for method in linkage_methods:
    print(f"\n=== Método: {method} ===")
    Z = linkage(X_scaled, method=method)  # matriz de enlace
    # Cophenetic correlation: mide cuánto preserva la jerarquía las distancias originales
    c, coph_dists = cophenet(Z, Y)
    print(f"Cophenetic correlation (método={method}): {c:.4f}")
    results[method] = {'Z': Z, 'cophenet': c}

    # Dendrograma (plot grande)
    plt.figure(figsize=(10, 4))
    dn = dendrogram(Z, truncate_mode='level', p=5, no_labels=True, color_threshold=None)
    plt.title(f'Dendrogram (linkage={method}) — truncated (p=5)')
    plt.xlabel('Clusters (truncated)')
    plt.ylabel('Distancia')
    plt.tight_layout()
    plt.savefig(f'dendrogram_{method}_truncated.png')
    plt.show()

    # Dendrograma completo (solo si n pequeño; aquí n≈200 - cuidado)
    # Si quieres ver el dendrograma completo, descomenta las siguientes líneas:
    # plt.figure(figsize=(12,6))
    # dendrogram(Z)
    # plt.title(f'Dendrogram completo (linkage={method})')
    # plt.xlabel('Índice del punto')
    # plt.ylabel('Distancia')
    # plt.show()

# ---------- 5. Elegir método y cortar el dendrograma ----------
# Elegimos 'ward' por ejemplo (suele producir clusters compactos)
chosen = 'ward'
Z_chosen = results[chosen]['Z']

# Opciones de corte:
# a) cortar por número de clusters k
k = 5
labels_k = fcluster(Z_chosen, k, criterion='maxclust')
# b) o cortar por umbral de distancia (ej: t = 7)
# t = 7
# labels_t = fcluster(Z_chosen, t, criterion='distance')

df['hier_cluster_k'+str(k)] = labels_k - 1  # labels desde 0 para consistencia

print("\nConteo por cluster (k={}):".format(k))
print(df['hier_cluster_k'+str(k)].value_counts().sort_index())

# ---------- 6. Evaluación (Silhouette) ----------
# Silhouette solo válido si hay >=2 clusters
n_clusters = len(np.unique(labels_k))
if n_clusters >= 2:
    # silhouette sobre puntos completos
    sil = silhouette_score(X_scaled, labels_k)
    print(f"\nSilhouette score (k={k}): {sil:.4f}")

    # Silhouette por cluster (promedio local)
    for c in range(1, n_clusters+1):
        mask = labels_k == c
        if mask.sum() > 1:
            s = silhouette_score(X_scaled[mask], [0]*mask.sum())  # no es correcto local; preferimos calcular global
    # Nota: la forma correcta es silhouette_score sobre todas las etiquetas (ya hecho).
else:
    print("\nNo hay suficientes clusters para silhouette.")

# ---------- 7. Visualización en 2D (scatter con colores de cluster) ----------
plt.figure(figsize=(8,6))
palette = sns.color_palette("tab10", n_colors=n_clusters)
for c in range(n_clusters):
    mask = df['hier_cluster_k'+str(k)] == c
    plt.scatter(df.loc[mask, features[0]], df.loc[mask, features[1]],
                label=f'Cluster {c}', alpha=0.7, s=50)
plt.title(f'Clustering jerárquico (linkage={chosen}, k={k})')
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.legend()
plt.grid(True)
plt.savefig(f'hierarchical_clusters_{chosen}_k{k}.png')
plt.show()

# ---------- 8. Centroides aproximados ----------
centroids = df.groupby('hier_cluster_k'+str(k))[features].mean()
print("\nCentroides (por cluster):")
print(centroids)

# ---------- 9. Guardar resultados ----------
out_csv = f'mall_customers_hierarchical_{chosen}_k{k}.csv'
df.to_csv(out_csv, index=False)
print(f"\nResultados guardados en: {out_csv}")
print("Figuras guardadas: dendrogram_{method}_truncated.png, hierarchical_clusters_{method}_k{k}.png")
