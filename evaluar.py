# Evalua los dos modelos con el conjunto de prueba y genera las figuras del reporte
import json

import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from entrenar import cargar_datos

CLASES = ["avión", "automóvil", "pájaro", "gato", "venado",
          "perro", "rana", "caballo", "barco", "camión"]

# cargamos las imagenes de prueba (son las mismas que en entrenar.py por la semilla)
_, _, (x_te, y_te) = cargar_datos()
modelos = {n: keras.models.load_model(f"resultados/modelo_{n}.keras") for n in "AB"}
historial = {n: json.load(open(f"resultados/historial_{n}.json")) for n in "AB"}
x_prueba = {"A": x_te.astype("float32"), "B": x_te.astype("float32") / 255.0}

for n in "AB":
    perdida, exactitud = modelos[n].evaluate(x_prueba[n], y_te, verbose=0)
    print(f"Modelo {n}: exactitud en prueba = {exactitud:.4f}, pérdida = {perdida:.4f}")

# 1. curvas de aprendizaje de A y B en la misma figura
# el sobreajuste empieza en la epoca donde la perdida de validacion es minima
epoca_sobreajuste = int(np.argmin(historial["A"]["val_loss"])) + 1
print(f"Sobreajuste del Modelo A: a partir de la época {epoca_sobreajuste} "
      "(mínima pérdida de validación)")

fig, ejes = plt.subplots(1, 2, figsize=(13, 5))
for n, color in [("A", "red"), ("B", "blue")]:
    h = historial[n]
    ep = range(1, len(h["loss"]) + 1)
    ejes[0].plot(ep, h["loss"], color=color, ls="--", label=f"{n} entrenamiento")
    ejes[0].plot(ep, h["val_loss"], color=color, label=f"{n} validación")
    ejes[1].plot(ep, h["accuracy"], color=color, ls="--", label=f"{n} entrenamiento")
    ejes[1].plot(ep, h["val_accuracy"], color=color, label=f"{n} validación")
for ax, titulo in zip(ejes, ["Pérdida", "Exactitud"]):
    ax.axvline(epoca_sobreajuste, color="gray", ls=":", label="sobreajuste A")
    ax.set(title=titulo, xlabel="Época")
    ax.legend()
plt.tight_layout()
plt.savefig("resultados/curvas_aprendizaje.png")

# 2. matriz de confusion del modelo B
# la prediccion es la clase con mayor probabilidad
y_pred = np.argmax(modelos["B"].predict(x_prueba["B"], verbose=0), axis=1)
cm = confusion_matrix(y_te, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(xticks_rotation=45)
disp.ax_.set(xlabel="Predicción", ylabel="Clase real", title="Matriz de confusión - Modelo B")
plt.tight_layout()
plt.savefig("resultados/matriz_confusion_B.png")

# sumamos los errores en ambos sentidos para encontrar el par que mas se confunde
mutua = cm + cm.T
np.fill_diagonal(mutua, 0)
i, j = np.unravel_index(np.argmax(mutua), mutua.shape)
print(f"Par con mayor confusión mutua: {CLASES[i]} <-> {CLASES[j]} "
      f"({cm[i, j]} + {cm[j, i]} errores)")

# 3. mapas de caracteristicas de la primera convolucion del modelo B
# usamos la primera imagen de prueba que el modelo clasifico bien
k = int(np.flatnonzero(y_pred == y_te)[0])
modelo_b = modelos["B"]
primera_conv = next(capa for capa in modelo_b.layers if isinstance(capa, keras.layers.Conv2D))
extractor = keras.Model(modelo_b.inputs, primera_conv.output)
mapas = extractor.predict(x_prueba["B"][k:k + 1], verbose=0)[0]

# mostramos la imagen original y 8 de los 32 mapas
fig, ejes = plt.subplots(1, 9, figsize=(18, 2.5))
ejes[0].imshow(x_te[k])
ejes[0].set_title(CLASES[y_te[k]])
for f in range(8):
    ejes[f + 1].imshow(mapas[:, :, f], cmap="gray")
    ejes[f + 1].set_title(f"filtro {f}")
for ax in ejes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("resultados/mapas_caracteristicas_B.png")
print("Figuras guardadas en resultados/")
