# =====================================================
# 🌸 Clasificación con una red neuronal (MLP)
# =====================================================

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 1️⃣ Cargar el dataset
iris = load_iris()
X = iris.data
y = iris.target

# 2️⃣ Dividir en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3️⃣ Escalar los datos (muy importante para redes neuronales)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4️⃣ Crear el modelo MLP
mlp = MLPClassifier(
    hidden_layer_sizes=(10, 8, 6),  # 3 capas ocultas
    activation='relu',
    solver='adam',
    max_iter=1000,
    random_state=42
)

# 5️⃣ Entrenar el modelo
mlp.fit(X_train, y_train)

# 6️⃣ Hacer predicciones
y_pred = mlp.predict(X_test)

# 7️⃣ Evaluar resultados
print("Exactitud del modelo:", accuracy_score(y_test, y_pred))
print("\nMatriz de confusión:")
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.show()

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
