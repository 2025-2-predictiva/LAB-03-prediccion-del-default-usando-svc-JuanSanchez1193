# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando PCA. El PCA usa todas las componentes.
# - Estandariza la matriz de entrada.
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una maquina de vectores de soporte (svm).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#
import os
import json
import gzip
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    make_scorer,
    confusion_matrix
)

# ---------------------------------------------------------------
# 1. Carga de datos
# ---------------------------------------------------------------
path_test = "files/input/test_data.csv.zip"
path_train = "files/input/train_data.csv.zip"

test_data = pd.read_csv(path_test, compression="zip", index_col=False)
train_data = pd.read_csv(path_train, compression="zip", index_col=False)

# ---------------------------------------------------------------
# 2. Limpieza y preparación básica
# ---------------------------------------------------------------
# Renombrar la columna objetivo
col_rename = {"default payment next month": "default"}
for df in [train_data, test_data]:
    df.rename(columns=col_rename, inplace=True)
    df.drop(columns=["ID"], inplace=True)
    df.query("MARRIAGE != 0 and EDUCATION != 0", inplace=True)
    df["EDUCATION"] = df["EDUCATION"].clip(upper=4)

# ---------------------------------------------------------------
# 3. Separar variables predictoras y objetivo
# ---------------------------------------------------------------
y_train = train_data.pop("default")
y_test = test_data.pop("default")
X_train, X_test = train_data, test_data

# ---------------------------------------------------------------
# 4. Definir el pipeline del modelo
# ---------------------------------------------------------------
cat_vars = ["SEX", "EDUCATION", "MARRIAGE"]
num_vars = [col for col in X_train.columns if col not in cat_vars]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(), cat_vars),
    ("numeric", StandardScaler(), num_vars)
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("pca", PCA()),
    ("feature_selection", SelectKBest(score_func=f_classif)),
    ("classifier", SVC(kernel="rbf", random_state=42))
])

# ---------------------------------------------------------------
# 5. Configurar GridSearchCV para la validación cruzada
# ---------------------------------------------------------------
param_grid = {
    "pca__n_components": [20, X_train.shape[1] - 2],
    "feature_selection__k": [12],
    "classifier__gamma": [0.1]
}

model = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=10,
    scoring=make_scorer(balanced_accuracy_score),
    n_jobs=-1,
    refit=True,
    verbose=1
)

# ---------------------------------------------------------------
# 6. Entrenar el modelo
# ---------------------------------------------------------------
model.fit(X_train, y_train)

# ---------------------------------------------------------------
# 7. Guardar el modelo comprimido
# ---------------------------------------------------------------
os.makedirs("files/models", exist_ok=True)
model_path = "files/models/model.pkl.gz"

with gzip.open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"Modelo guardado exitosamente en: {model_path}")

# ---------------------------------------------------------------
# 8. Calcular y guardar métricas
# ---------------------------------------------------------------
def calculate_metrics(model, X, y, dataset_name):
    y_pred = model.predict(X)
    return {
        "type": "metrics",
        "dataset": dataset_name,
        "precision": precision_score(y, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1_score": f1_score(y, y_pred, zero_division=0)
    }

# ---------------------------------------------------------------
# 9. Calcular matrices de confusión
# ---------------------------------------------------------------
def calculate_confusion_matrix_entry(model, X, y, dataset_name):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    return {
        "type": "cm_matrix",
        "dataset": dataset_name,
        "true_0": {"predicted_0": int(cm[0, 0]), "predicted_1": int(cm[0, 1])},
        "true_1": {"predicted_0": int(cm[1, 0]), "predicted_1": int(cm[1, 1])}
    }

# ---------------------------------------------------------------
# 10. Guardar resultados en un JSON (una línea por entrada)
# ---------------------------------------------------------------
def save_results(model, X_train, X_test, y_train, y_test):
    os.makedirs("files/output", exist_ok=True)
    output_path = "files/output/metrics.json"

    entries = [
        calculate_metrics(model, X_train, y_train, "train"),
        calculate_metrics(model, X_test, y_test, "test"),
        calculate_confusion_matrix_entry(model, X_train, y_train, "train"),
        calculate_confusion_matrix_entry(model, X_test, y_test, "test")
    ]

    with open(output_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    print(f"Métricas y matrices guardadas en: {output_path}")

# ---------------------------------------------------------------
# 11. Ejecutar todo el proceso de evaluación
# ---------------------------------------------------------------
save_results(model, X_train, X_test, y_train, y_test)
