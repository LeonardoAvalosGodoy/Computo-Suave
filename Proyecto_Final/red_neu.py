import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, f1_score, mean_absolute_error
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor, MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
CARPETA_DATOS = "datasets"
CARPETA_SALIDA = "salidas"
os.makedirs(CARPETA_SALIDA, exist_ok=True)


def cargar(nombre):
    if nombre == "entregas":
        df = pd.read_csv(CARPETA_DATOS + "/Food_Delivery_Times.csv")
        X = df.drop(columns=["Order_ID", "Delivery_Time_min"])
        y = df["Delivery_Time_min"].astype(float)
        return X, y, "regresion"
    df = pd.read_csv(CARPETA_DATOS + "/train.csv")
    X = df.drop(columns=["price_range"])
    y = df["price_range"].astype(int)
    return X, y, "clasificacion"


def preparar(X, y, tarea):
    estrat = y if tarea == "clasificacion" else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=estrat)
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pasos = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
    if cat:
        pasos.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                           OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat))
    prep = ColumnTransformer(pasos).fit(Xtr)
    return prep.transform(Xtr), prep.transform(Xte), ytr.to_numpy(), yte.to_numpy()


def calcular_metricas(tarea, real, predicho):
    if tarea == "regresion":
        r = np.corrcoef(real, predicho)[0, 1]
        r2 = r2_score(real, predicho)
        error = mean_absolute_error(real, predicho)
        return {"R": r, "R2": r2, "Error_min": error}
    f1 = f1_score(real, predicho, average="macro")
    exactitud = float(np.mean(real == predicho))
    return {"F1": f1, "Exactitud": exactitud}


def mostrar(titulo, tarea, m):
    print(titulo)
    if tarea == "regresion":
        print("  R =", round(m["R"], 4), " R2 =", round(m["R2"], 4), " Error promedio =", round(m["Error_min"], 2), "min")
    else:
        print("  F1 =", round(m["F1"], 4), " Exactitud =", round(m["Exactitud"], 4))


def guardar_resultados(modelo, resultados):
    filas = []
    for dataset, m in resultados:
        fila = {"Modelo": modelo, "Dataset": dataset}
        fila.update(m)
        filas.append(fila)
    pd.DataFrame(filas).to_csv(CARPETA_SALIDA + "/metricas_" + modelo + ".csv", index=False)


CONFIG = dict(hidden_layer_sizes=(16,), activation="relu", alpha=1e-4, learning_rate_init=1e-3)

if __name__ == "__main__":
    print("MODELO 1: RED NEURONAL")
    print("1 capa oculta de 16 neuronas, ReLU\n")
    resultados = []
    problemas = [("entregas", "Entregas de comida (regresion)"), ("celulares", "Celulares (clasificacion)")]
    for nombre, titulo in problemas:
        X, y, tarea = cargar(nombre)
        Xtr, Xte, ytr, yte = preparar(X, y, tarea)
        inicio = time.time()
        Red = MLPRegressor if tarea == "regresion" else MLPClassifier
        red = Red(max_iter=1000, random_state=SEED, **CONFIG).fit(Xtr, ytr)
        predicho = red.predict(Xte)
        m = calcular_metricas(tarea, yte, predicho)
        mostrar(titulo, tarea, m)
        print("  Tiempo:", round(time.time() - inicio, 1), "s\n")
        resultados.append((nombre, m))
    guardar_resultados("neuronal", resultados)
    print("Listo.")
