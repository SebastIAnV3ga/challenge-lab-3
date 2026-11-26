"""
Entrena el clasificador de estado de maquinaria y lo guarda en un .pkl.

Se corre una sola vez (y otra vez cada que cambies el CSV):
    python entrenar.py
"""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ARCHIVO_DATOS = "sensores_planta.csv"
ARCHIVO_MODELO = "modelo_mantenimiento.pkl"
FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]

# 1. Leer y limpiar
df = pd.read_csv(ARCHIVO_DATOS)
filas_antes = len(df)
df = df.dropna()
print(f"Registros leídos: {filas_antes} (descartados por nulos: {filas_antes - len(df)})")
print("Distribución por estado:")
print(df["estado"].value_counts().sort_index().to_string(), "\n")

X = df[FEATURES]
y = df["estado"]

# 2. Separar 80/20. 'stratify' mantiene la proporción de clases en ambos
#    lados; con tan pocos datos evita que el test se quede sin algún estado.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Entrenar
modelo = RandomForestClassifier(n_estimators=200, random_state=42)
modelo.fit(X_train, y_train)

# 4. Evaluar
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo (Accuracy): {precision * 100:.2f}%")

if precision < 0.80:
    print("Ojo: no llega al 80% que pide el reto. Revisa el CSV antes de entregar.")

# 5. Guardar
joblib.dump(modelo, ARCHIVO_MODELO)
print(f"Modelo guardado en {ARCHIVO_MODELO}")
