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


def algoritmo_genetico(crear, evaluar, cruzar, mutar, pob=30, gens=40, elite=2, torneo=3, rng=None):
    rng = rng or np.random.default_rng(SEED)
    poblacion = [crear(rng) for _ in range(pob)]
    aptitud = np.array([evaluar(ind) for ind in poblacion])
    historial = []
    for g in range(gens):
        orden = np.argsort(-aptitud)
        historial.append((g, float(aptitud[orden[0]]), float(np.mean(aptitud))))
        nueva = [poblacion[i] for i in orden[:elite]]
        while len(nueva) < pob:
            p1 = poblacion[max(rng.choice(pob, torneo, replace=False), key=lambda i: aptitud[i])]
            p2 = poblacion[max(rng.choice(pob, torneo, replace=False), key=lambda i: aptitud[i])]
            nueva.append(mutar(cruzar(p1, p2, rng), rng))
        poblacion = nueva
        aptitud = np.array([evaluar(ind) for ind in poblacion])
    mejor = int(np.argmax(aptitud))
    historial.append((gens, float(aptitud[mejor]), float(np.mean(aptitud))))
    return poblacion[mejor], float(aptitud[mejor]), historial


def ag_pesos(Xtr, ytr, tarea, pob=60, gens=150, rng=None):
    rng = rng or np.random.default_rng(SEED)
    n = Xtr.shape[1]

    if tarea == "regresion":
        promedio = ytr.mean()
        desviacion = ytr.std()
        y_escalada = (ytr - promedio) / desviacion
        tam = n + 1

        def predecir(w, X):
            return X @ w[:-1] + w[-1]

        def evaluar(w):
            return -np.mean((predecir(w, Xtr) - y_escalada) ** 2)
    else:
        clases = len(np.unique(ytr))
        tam = (n + 1) * clases
        Y = np.eye(clases)[ytr]

        def salidas(w, X):
            W = w.reshape(n + 1, clases)
            return X @ W[:-1] + W[-1]

        def predecir(w, X):
            return salidas(w, X).argmax(1)

        def evaluar(w):
            z = salidas(w, Xtr)
            z = z - z.max(1, keepdims=True)
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            return float(np.mean(np.sum(Y * np.log(p + 1e-12), 1)))

    def crear(r):
        return r.normal(0, 0.5, tam)

    def cruzar(a, b, r):
        alfa = r.random(tam)
        return alfa * a + (1 - alfa) * b

    def mutar(w, r, tasa=0.1, sigma=0.15):
        cambia = r.random(tam) < tasa
        w = w.copy()
        w[cambia] += r.normal(0, sigma, cambia.sum())
        return w

    mejor_w, _, _ = algoritmo_genetico(crear, evaluar, cruzar, mutar, pob=pob, gens=gens, rng=rng)

    if tarea == "regresion":
        return lambda X: predecir(mejor_w, X) * desviacion + promedio
    return lambda X: predecir(mejor_w, X)


if __name__ == "__main__":
    print("MODELO 2: ALGORITMO GENETICO")
    print("Busca los pesos de un modelo lineal: 60 individuos, 150 generaciones\n")
    resultados = []
    problemas = [("entregas", "Entregas de comida (regresion)"), ("celulares", "Celulares (clasificacion)")]
    for nombre, titulo in problemas:
        X, y, tarea = cargar(nombre)
        Xtr, Xte, ytr, yte = preparar(X, y, tarea)
        inicio = time.time()
        modelo = ag_pesos(Xtr, ytr, tarea)
        predicho = modelo(Xte)
        m = calcular_metricas(tarea, yte, predicho)
        mostrar(titulo, tarea, m)
        print("  Tiempo:", round(time.time() - inicio, 1), "s\n")
        resultados.append((nombre, m))
    guardar_resultados("genetico", resultados)
    print("Listo.")
