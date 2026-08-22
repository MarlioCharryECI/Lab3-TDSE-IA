# Lab 3 RetailGo — TDSE 2026-2

Clasificación de incidentes de tienda (RetailGo) en 5 categorías, comparando dos alternativas técnicas: **Construir** una red neuronal desde cero y **Ajustar** un modelo preentrenado (BETO) mediante fine-tuning.

Curso Transformación Digital y Sistemas Empresariales, Escuela Colombiana de Ingeniería Julio Garavito.
Autores: Marlio José Charry Espitia y Daniel Felipe Hueso Rueda.

- `CONTEXT.md` — enunciado y reglas completas del laboratorio.
- `SOLUTIONS.md` — bitácora con todas las decisiones tomadas, comandos ejecutados y resultados reales (accuracy, F1 macro, tiempos, entorno). Es la evidencia del laboratorio.

## Estructura del repositorio

```
.
├── data/
│   ├── L3_RetailGo_Lab3_Datos_y_Matriz.xlsx   # dataset del laboratorio (hoja "incidentes")
│   └── DATOS_RETAILGO.csv                     # dataset de otro ejercicio, no usado aqui
├── src/
│   ├── data_prep.py       # limpieza de duplicados + split estratificado (train/val/test)
│   ├── train_alt_a.py     # Alternativa A: TF-IDF + red densa (TensorFlow/Keras)
│   └── train_alt_b.py     # Alternativa B: fine-tuning de BETO (PyTorch + Transformers)
├── outputs/
│   ├── splits/             # train.csv, val.csv, test.csv generados por data_prep.py
│   ├── resultados_alt_a.json
│   ├── resultados_alt_b.json
│   └── train_alt_b_log.txt
├── requirements.txt
├── CONTEXT.md
└── SOLUTIONS.md
```

## Requisitos

- Python 3.13 (probado con 3.13.4)
- Windows, macOS o Linux. Los tiempos documentados en `SOLUTIONS.md` corresponden a una corrida en CPU sobre Windows.

## Instalación

Crear un entorno virtual dedicado al proyecto (no reutilizar el venv de otro repositorio):

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

Instalar las dependencias comunes:

```bash
pip install -r requirements.txt
```

> Si tu `pip` global está configurado con un índice privado de otra organización (revisa `pip config list` o `%APPDATA%\pip\pip.ini` en Windows) y falla la instalación, fuerza el índice público así:
> `pip install -r requirements.txt --index-url https://pypi.org/simple`

Instalar PyTorch aparte (no está en `requirements.txt` porque su build correcta depende de tu hardware):

```bash
# CPU (recomendado si no tienes GPU NVIDIA, o si tu conexión es lenta: la build CUDA pesa varios GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# GPU NVIDIA con CUDA 12.x
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Datos

El archivo `data/L3_RetailGo_Lab3_Datos_y_Matriz.xlsx` ya está incluido en el repositorio, en la hoja `incidentes`. No requiere ninguna descarga adicional.

## Cómo ejecutar

Los tres scripts se corren en orden desde la raíz del proyecto:

```bash
python src/data_prep.py     # limpia duplicados y genera outputs/splits/{train,val,test}.csv
python src/train_alt_a.py   # entrena Alternativa A y guarda outputs/resultados_alt_a.json
python src/train_alt_b.py   # entrena Alternativa B y guarda outputs/resultados_alt_b.json
```

`train_alt_b.py` descarga automáticamente los pesos preentrenados de BETO (~440 MB) la primera vez que se ejecuta; requiere conexión a internet.

## Resultados

Las métricas, tiempos, hardware usado y todas las decisiones técnicas (con su justificación) están documentadas en detalle en [`SOLUTIONS.md`](SOLUTIONS.md). Los archivos crudos de evidencia quedan en `outputs/`.
