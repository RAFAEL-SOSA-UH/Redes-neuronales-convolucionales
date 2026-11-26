# CNN sobre CIFAR-10 — Práctica ID0311

Instalación (Python 3.12):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Desde esta carpeta:

1. Prueba de memoria (`POR_CLASE = 100` en `entrenar.py`):
   ```powershell
   .\.venv\Scripts\python.exe entrenar.py
   ```
2. Entrenamiento final: en `entrenar.py` poner `POR_CLASE = None` (usa `FRACCION = 0.75`) y volver a correr.
3. Evaluación y figuras:
   ```powershell
   .\.venv\Scripts\python.exe evaluar.py
   ```

Las figuras y modelos quedan en `resultados/`.

- **Modelo A:** entrada en [0, 255], 2 bloques Conv(ReLU, padding `same`) + MaxPool, Flatten, Dense. Sin regularización.
- **Modelo B:** misma estructura, entrada normalizada a [0, 1], padding `valid`, RandomFlip + RandomRotation,
  Dropout, GlobalAveragePooling2D y EarlyStopping.
