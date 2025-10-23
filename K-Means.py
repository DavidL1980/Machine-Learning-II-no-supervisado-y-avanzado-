import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


"""
con cls limpio la consola

los datos son:
genero 
edad
ingresos anuales
puntuación de gastos
"""


#==================Carga de datos==================
df = pd.read_csv('C:/Users/David/Documents/Cursos/Temario_especializacion_ciencia_de_datos/6-Machine Learning II (no supervisado y avanzado)/Mall_Customers.csv')
print(df.head())
print("\n =========================================Información del dataset: \n")   
print(df.info())
print("\n ================================================================== \n")
# Revisar valores nulos
print(df.isnull().sum())
print("\n ================================================================== \n")

# Seleccionar las dos columnas clásicas para segmentación visual
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values


#=================escalado (recomendado para k-means)=================
scaler = StandardScaler()
# es una clase de la biblioteca sklearn que se utiliza para estandarizar las características de los datos.
# Estandarizar significa centrar los datos alrededor de la media con una desviación estándar de 1.
# Esto es importante para algoritmos como K-Means que son sensibles a la escala de las características.

X_scaled = scaler.fit_transform(X)
# fit_transform: ajusta el escalador a los datos y luego transforma los datos. 
# Primero calcula la media y la desviación estándar de cada característica (fit) y luego aplica la transformación (transform) para escalar los datos.
print("\n Datos escalados: \n", X_scaled)
print("\n ================================================================== \n")

#================Elbow method (Inertia/WCSS)=================
inertia = []
K = range(1, 11)  # probamos con k de 1 a 10 clusters para ver cual es el mejor. Para cada k se entrena un modelo KMeans
# con los datos estandarizados y se calcula la inercia (suma de las distancias al cuadrado dentro del cluster, WCSS).
# La inercia se almacena en la lista inertia para luego graficarla y buscar el "codo" que indica el número óptimo de clusters.
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)  # inertia es la suma de las distancias al cuadrado dentro del cluster (WCSS)

"""
El ciclo anterior es para determinar el número óptimo de clusters (k) para el algoritmo K-Means utilizando el método del codo (Elbow Method).
el K crea un rango de valores de 1 a 10 para k (número de clusters).
Para cada valor de k, se crea un modelo KMeans, se ajusta a los datos
escalados y se almacena la inercia (suma de las distancias al cuadrado dentro del cluster) en la lista inertia.

kmeans.fit: entrena el modelo K-Means con los datos proporcionados (X_scaled).
kmeans.inertia_: es un atributo del modelo KMeans que representa la inercia del modelo, es decir, la suma de las distancias al cuadrado dentro del cluster (WCSS).
"""

plt.figure(figsize=(8, 4))
plt.plot(list(K), inertia, 'bo-')
plt.xlabel('Número de clusters (k)')
plt.ylabel('Inercia (WCSS)')   
plt.title('Método del Codo para determinar el número óptimo de clusters')
plt.xticks(list(K))
plt.grid(True)
plt.savefig('Elbow_Method.png')
plt.show()

#=================Silhouette Score=================
silhouette_scores = []
K = range(2, 11)  # Silhouette score no se puede calcular para k=1, por eso empezamos en 2
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)  # fit_predict ajusta el modelo y devuelve las etiquetas de los clusters
    score = silhouette_score(X_scaled, labels)  # calcula el silhouette score para las etiquetas obtenidas
    silhouette_scores.append(score)

plt.figure(figsize=(8, 4))
plt.plot(list(K), silhouette_scores, marker='o')
plt.xlabel('Número de clusters (k)')
plt.ylabel('Silhouette Score')  
plt.title('Silhouette Score para diferentes números de clusters')
plt.xticks(list(K))
plt.grid(True)
plt.savefig('Silhouette_Score.png')
plt.show()

#=================K-Means con k óptimo=================
optimal_k = 5  # este valor se elige basado en los gráficos anteriores (Elbow Method y Silhouette Score)
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
labels = kmeans.fit_predict(X_scaled)  # fit_predict ajusta el modelo y devuelve las etiquetas de los clusters
df['kmeans_cluster'] = labels  # asigna las etiquetas de los clusters al DataFrame original

centroids_scaled = kmeans.cluster_centers_  # obtiene los centroides de los clusters  
centroids = scaler.inverse_transform(centroids_scaled)  # desescala los centroides para interpretarlos en la escala original   

print("\n Centroides de los clusters (en escala estandarizada): \n", centroids)
print("\nConteo por cluster:")
print(df['kmeans_cluster'].value_counts().sort_index())  # asigna las etiquetas de los clusters al DataFrame original

print("\nCentroides (Annual Income, Spending Score):")
for i, centroid in enumerate(centroids):
    print(f"Cluster {i}: Income = {centroid[0]:.2f}, Spending Score = {centroid[1]:.2f}")
print("\n ================================================================== \n")


#=================gráfica final (anual income vs spending score)=================
plt.figure(figsize=(10, 6))
for cluster in range(optimal_k):
    cluster_data = df[df['kmeans_cluster'] == cluster]
    plt.scatter(cluster_data['Annual Income (k$)'], cluster_data['Spending Score (1-100)'], label=f'Cluster {cluster}')

# centroides en la escala original
plt.scatter(centroids[:, 0], centroids[:, 1], s=300, c='red', marker='X', label='Centroides')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('K-Means Clustering (k=5)')
plt.legend()
plt.grid(True)
plt.savefig('KMeans_Clusters.png')
plt.show()

# ---------- 7. Guardar resultados ----------
df.to_csv('mall_customers_kmeans_results.csv', index=False)
print("\nResultados guardados en mall_customers_kmeans_results.csv")
print("Gráficas guardadas: elbow_inertia.png, silhouette_scores.png, kmeans_clusters.png")


"""
3) Interpretación de los resultados (qué buscar)

Elbow (Inertia/WCSS): busca el “codo” donde la reducción de inercia empieza a ser menor; eso sugiere un k razonable.
Silhouette: valores en [-1,1]. Valores cercanos a 1 indican clusters bien separados; valores cercanos a 0 indican solapamiento; negativos indican mala asignación. Úsalo para comparar candidatos de k.
Centroides: te dicen el perfil medio de cada segmento — por ejemplo, un cluster con Income ~ 80 y Spending Score ~ 80 son clientes de alto ingreso y alto gasto (segmento premium).
Conteo por cluster: revisa si hay clusters muy pequeños (posible overfitting o ruido).

4) Variaciones / mejoras prácticas

Normalizar o escalar (ya lo hicimos).
Probar features adicionales (edad) — siempre justificar incluir variables (evitar mezclar escalas sin escalar).
Repetir KMeans con n_init alto (≥10) para evitar malas inicializaciones.
Usar PCA o TSNE si quieres visualizar en 2D si usas más características.
Comparar con DBSCAN o Clustering Jerárquico (si sospechas formas no esféricas).

"""