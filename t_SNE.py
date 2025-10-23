
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sns.set(style="whitegrid")
plt.rcParams['figure.dpi'] = 120

#==================Carga de datos==================
df = pd.read_csv('C:/Users/David/Documents/Cursos/Temario_especializacion_ciencia_de_datos/6-Machine Learning II (no supervisado y avanzado)/Mall_Customers.csv')
print(df.head())

# ---------- 2. Selección de features ----------
# Puedes usar solo dos features, o varias. Aquí usamos Age, Annual Income, Spending Score
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values

# ---------- 3. Estandarizar ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 4. (Opcional pero recomendado) PCA preliminar para acelerar t-SNE ----------
# Si tienes muchas dimensiones o muchos puntos, reduce a e.g. 10-50 componentes.
use_pca_pre = True
pca_components = 10

if use_pca_pre:
    pca = PCA(n_components=min(pca_components, X_scaled.shape[1]))
    X_pca = pca.fit_transform(X_scaled)
    print("PCA previa: varianza explicada acumulada (PCA preliminar):",
          np.round(np.cumsum(pca.explained_variance_ratio_)[:pca.n_components_], 3))
else:
    X_pca = X_scaled

# ---------- 5. Configurar y ejecutar t-SNE ----------
#Parámetros de t-SNE
perplexity = 30
learning_rate = 'auto'  # Recomendado en versiones recientes
max_iter = 1000  # Número de iteraciones
random_state = 42
use_pca_pre = True  # Suponiendo que usas PCA para inicialización

# Inicializar t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=perplexity,
    learning_rate=learning_rate,
    max_iter=max_iter,  # Cambiado de n_iter a max_iter
    init='pca' if use_pca_pre else 'random',
    random_state=random_state,
    metric='euclidean',
    verbose=1
)

# Aplicar t-SNE
X_tsne = tsne.fit_transform(X_pca)

# ---------- 6. DataFrame con resultados ----------
df_tsne = df.copy()
df_tsne['TSNE1'] = X_tsne[:,0]
df_tsne['TSNE2'] = X_tsne[:,1]

# Si quieres colorear por una variable (ej. Gender o cluster), cámbialo aquí:
color_by = 'Gender'  # o None, o 'some_cluster_label' si ya hiciste clustering
print("Mostrando TSNE coloreado por:", color_by)

# ---------- 7. Visualización ----------
plt.figure(figsize=(8,6))
if color_by and color_by in df_tsne.columns:
    categories = df_tsne[color_by].unique()
    palette = sns.color_palette("tab10", n_colors=len(categories))
    for i, cat in enumerate(categories):
        mask = df_tsne[color_by] == cat
        plt.scatter(df_tsne.loc[mask, 'TSNE1'], df_tsne.loc[mask, 'TSNE2'],
                    s=50, alpha=0.8, label=str(cat))
    plt.legend(title=color_by)
else:
    plt.scatter(df_tsne['TSNE1'], df_tsne['TSNE2'], s=40, alpha=0.8)

plt.title(f"t-SNE (perplexity={perplexity}, lr={learning_rate}, n_iter={max_iter})")
plt.xlabel("TSNE1")
plt.ylabel("TSNE2")
plt.grid(True)
plt.tight_layout()
plt.savefig("tsne_plot.png")
plt.show()

# ---------- 8. Guardar resultados ----------
df_tsne.to_csv("mall_customers_tsne_results.csv", index=False)
print("Resultados guardados: mall_customers_tsne_results.csv")
print("Gráfico guardado: tsne_plot.png")

# ---------- 9. Consejos prácticos ----------
# - Si la nube sale muy compacta o muy dispersa, prueba distintos 'perplexity' (5, 15, 30, 50).
# - Evita perplexity >= n_samples/3.
# - Intenta varias semillas (random_state) para comprobar estabilidad.
# - Para datasets grandes (>5000), considera usar UMAP como alternativa más rápida.


"""
Explicación rápida de las piezas claves
Estandarizar antes de reducir es esencial (evita que variables con escala mayor dominen).
PCA previo: acelera t-SNE y reduce ruido; funciona bien cuando tienes más de 3–5 features.
perplexity: controla cuántos vecinos efectivos considera t-SNE; valores típicos 5–50.
init='pca': inicializar con PCA suele dar convergencia más estable que inicialización aleatoria.
n_iter: aumentar a 1000 o más da resultados más consolidados.
Interpretación: t-SNE preserva la estructura local (vecindarios); no interpretes distancias globales entre grupos como medidas directas de similitud.

"""