# Entrena los dos modelos (A y B) y guarda los resultados en la carpeta resultados
import json
import os

import keras
import numpy as np
import psutil
import tensorflow as tf
from keras import layers
from sklearn.model_selection import train_test_split

POR_CLASE = None   # para la prueba de memoria se pone 100, si es None se usa FRACCION
FRACCION = 0.75    # usamos el 75% de las imagenes
EPOCAS_A = 30
EPOCAS_B = 60
SEMILLA = 42


def cargar_datos():
    # juntamos las 60,000 imagenes de cifar10
    (x1, y1), (x2, y2) = tf.keras.datasets.cifar10.load_data()
    x = np.concatenate([x1, x2])
    y = np.concatenate([y1, y2]).ravel()

    # tomamos la misma cantidad de imagenes de cada clase
    rng = np.random.default_rng(SEMILLA)
    indices = []
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = POR_CLASE if POR_CLASE else int(len(idx) * FRACCION)
        indices.extend(idx[:n])
    x, y = x[indices], y[indices]

    # separamos en 70% entrenamiento, 15% validacion y 15% prueba
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(x, y, test_size=0.30, stratify=y,
                                                random_state=SEMILLA)
    x_val, x_te, y_val, y_te = train_test_split(x_tmp, y_tmp, test_size=0.50,
                                                stratify=y_tmp, random_state=SEMILLA)
    return (x_tr, y_tr), (x_val, y_val), (x_te, y_te)


def modelo_a():
    # modelo base: dos bloques de convolucion + maxpool, flatten y capas densas
    return keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="Modelo_A")


def modelo_b():
    # modelo mejorado: misma estructura pero con aumento de datos, padding valid,
    # dropout y global average pooling en vez de flatten
    return keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.Conv2D(32, 3, padding="valid", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.Conv2D(64, 3, padding="valid", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.25),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ], name="Modelo_B")


def ram_mb():
    # memoria ram que esta usando el programa
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def main():
    keras.utils.set_random_seed(SEMILLA)
    os.makedirs("resultados", exist_ok=True)
    print(f"RAM disponible: {psutil.virtual_memory().available / 2**20:,.0f} MB")

    (x_tr, y_tr), (x_val, y_val), _ = cargar_datos()
    print(f"Entrenamiento: {len(y_tr)}  Validación: {len(y_val)}")

    for nombre, construir, epocas, normalizar in [("A", modelo_a, EPOCAS_A, False),
                                                  ("B", modelo_b, EPOCAS_B, True)]:
        # el modelo A usa los valores de 0 a 255 y el B los divide entre 255
        escala = 255.0 if normalizar else 1.0
        xt = x_tr.astype("float32") / escala
        xv = x_val.astype("float32") / escala

        modelo = construir()
        modelo.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                       metrics=["accuracy"])
        modelo.summary()

        # solo el modelo B usa detencion temprana
        callbacks = []
        if nombre == "B":
            callbacks.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True))

        hist = modelo.fit(xt, y_tr, validation_data=(xv, y_val), epochs=epocas,
                          batch_size=64, callbacks=callbacks, verbose=2)
        print(f"RAM usada por el proceso: {ram_mb():,.0f} MB")

        # guardamos el modelo y su historial para usarlos en evaluar.py
        modelo.save(f"resultados/modelo_{nombre}.keras")
        with open(f"resultados/historial_{nombre}.json", "w") as f:
            json.dump({k: [float(v) for v in vals] for k, vals in hist.history.items()}, f)


if __name__ == "__main__":
    main()
