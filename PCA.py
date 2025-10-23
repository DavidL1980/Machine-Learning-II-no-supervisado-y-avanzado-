import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA   

#==================Carga de datos==================
df = pd.read_csv('C:/Users/David/Documents/Cursos/Temario_especializacion_ciencia_de_datos/6-Machine Learning II (no supervisado y avanzado)/Mall_Customers.csv')
print(df.head())
print("\n =========================================Información del dataset: \n")   
print(df.info())
print("\n ================================================================== \n")
# Revisar valores nulos
print(df.isnull().sum())
print("\n ================================================================== \n")

# selección de características numéricas
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# escalar los datos. Ya que PCA es sensible a la escala de las variables, se norlalizan los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Aplicar PCA
pca = PCA(n_components=2)  # reducir a 2 componentes principales
X_pca = pca.fit_transform(X_scaled)

# e crea un data frame con las componentes principales
df_pca = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
print(df_pca.head())
print("\n ================================================================== \n")

# varianza explicada por cada componente principal: esto muestra que % de la varianza total en los datos originales es capturada por cada componente principal
print("Varianza explicada por cada componente principal: ", pca.explained_variance_ratio_)
print("Varianza explicada total: ", np.sum(pca.explained_variance_ratio_))  # debe ser 1.0 o cercano a 1.0
print("\n ================================================================== \n")

# Visualización de las componentes principales
plt.figure(figsize=(8,6))
plt.scatter(df_pca['PC1'], df_pca['PC2'], c='blue', edgecolor='k', s=50, alpha=0.7)
plt.title('PCA de Mall Customers')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.grid()
plt.show()


# Visualización de la varianza explicada
plt.figure(figsize=(8,6))  
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.xlabel('Número de componentes')
plt.ylabel('Varianza explicada acumulada')
plt.title('Varianza explicada acumulada por PCA')
plt.grid(True)
plt.show()




"""
Interpretación
PC1 y PC2 son las nuevas variables (componentes principales).
La varianza explicada indica cuánta información del dataset original se conserva.
Si la varianza total explicada ≥ 80%, significa que la reducción conserva buena parte de la información.
El gráfico de dispersión puede mostrar agrupaciones naturales (útiles antes de aplicar clustering).
"""