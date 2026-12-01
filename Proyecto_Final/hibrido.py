import os
import time
import warnings

import numpy as np
import pandas as pd
import json
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPRegressor, MLPClassifier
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


ACTIVACIONES = ["relu", "tanh", "logistic"]
NOMBRE_ACT = {"relu": "ReLU", "tanh": "tanh", "logistic": "sigmoide"}


def decodificar(c):
    capas = tuple(int(c["neuronas"][i]) for i in range(c["n_capas"]))
    return dict(hidden_layer_sizes=capas, activation=ACTIVACIONES[c["act"]],
                alpha=10 ** c["log_alpha"], learning_rate_init=10 ** c["log_lr"])


def ag_hiperparametros(Xtr, ytr, tarea, pob=14, gens=10, rng=None):
    rng = rng or np.random.default_rng(SEED)
    cache = {}
    if tarea == "regresion":
        cv = KFold(3, shuffle=True, random_state=SEED)
        metrica = "r2"
        Modelo = lambda **p: MLPRegressor(max_iter=600, early_stopping=True, random_state=SEED, **p)
    else:
        cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
        metrica = "f1_macro"
        Modelo = lambda **p: MLPClassifier(max_iter=600, early_stopping=True, random_state=SEED, **p)

    def crear(r):
        return {"n_capas": int(r.integers(1, 4)), "neuronas": r.integers(4, 129, 3).tolist(),
                "act": int(r.integers(0, 3)), "log_alpha": float(r.uniform(-5, 0)),
                "log_lr": float(r.uniform(-4, -1.5))}

    def clave(c):
        p = decodificar(c)
        return (p["hidden_layer_sizes"], p["activation"], round(c["log_alpha"], 2), round(c["log_lr"], 2))

    def evaluar(c):
        k = clave(c)
        if k not in cache:
            cache[k] = cross_val_score(Modelo(**decodificar(c)), Xtr, ytr, cv=cv, scoring=metrica).mean()
        return cache[k]

    def cruzar(a, b, r):
        hijo = {g: (a[g] if r.random() < .5 else b[g]) for g in a}
        hijo["neuronas"] = [a["neuronas"][i] if r.random() < .5 else b["neuronas"][i] for i in range(3)]
        return hijo

    def mutar(c, r, tasa=0.25):
        c = json.loads(json.dumps(c))
        if r.random() < tasa:
            c["n_capas"] = int(np.clip(c["n_capas"] + r.choice([-1, 1]), 1, 3))
        c["neuronas"] = [int(np.clip(v + r.normal(0, 16), 4, 128)) if r.random() < tasa else v for v in c["neuronas"]]
        if r.random() < tasa:
            c["act"] = int(r.integers(0, 3))
        if r.random() < tasa:
            c["log_alpha"] = float(np.clip(c["log_alpha"] + r.normal(0, .7), -5, 0))
        if r.random() < tasa:
            c["log_lr"] = float(np.clip(c["log_lr"] + r.normal(0, .4), -4, -1.5))
        return c

    mejor, _, _ = algoritmo_genetico(crear, evaluar, cruzar, mutar, pob=pob, gens=gens, rng=rng)
    red = Modelo(**decodificar(mejor)).fit(Xtr, ytr)
    return red, decodificar(mejor), len(cache)


def comparar():
    modelos = {"neuronal": "Red neuronal", "genetico": "Algoritmo genetico", "hibrido": "Hibrido (AG + RN)"}
    archivos = {"neuronal": "red_neuronal.py", "genetico": "algoritmo_genetico.py"}
    for m in ["neuronal", "genetico"]:
        if not os.path.exists(CARPETA_SALIDA + "/metricas_" + m + ".csv"):
            print("Para comparar, primero corre " + archivos[m])
            return
    tabla = pd.concat([pd.read_csv(CARPETA_SALIDA + "/metricas_" + m + ".csv") for m in modelos])
    print("COMPARACION DE LOS 3 MODELOS")
    for dataset, titulo, columnas in [("entregas", "Entregas de comida", ["R", "R2"]), ("celulares", "Celulares", ["F1", "Exactitud"])]:
        print(titulo)
        datos = tabla[tabla.Dataset == dataset].set_index("Modelo")
        for m, nombre in modelos.items():
            valores = "   ".join(c + " = " + str(round(datos.loc[m, c], 4)) for c in columnas)
            print("  " + nombre + ": " + valores)


if __name__ == "__main__":
    print("MODELO 3: HIBRIDO NEURO-GENETICO")
    print("El algoritmo genetico busca la configuracion de la red: 14 individuos, 10 generaciones\n")
    resultados = []
    problemas = [("entregas", "Entregas de comida (regresion)"), ("celulares", "Celulares (clasificacion)")]
    for nombre, titulo in problemas:
        X, y, tarea = cargar(nombre)
        Xtr, Xte, ytr, yte = preparar(X, y, tarea)
        inicio = time.time()
        red, config, probadas = ag_hiperparametros(Xtr, ytr, tarea)
        predicho = red.predict(Xte)
        m = calcular_metricas(tarea, yte, predicho)
        mostrar(titulo, tarea, m)
        capas = config["hidden_layer_sizes"]
        print("  Red elegida:", len(capas), "capa(s) con", capas, "neuronas,", NOMBRE_ACT[config["activation"]])
        print("  Redes probadas:", probadas, "  Tiempo:", round(time.time() - inicio, 1), "s\n")
        resultados.append((nombre, m))
    guardar_resultados("hibrido", resultados)
    comparar()
    print("\nListo.")
