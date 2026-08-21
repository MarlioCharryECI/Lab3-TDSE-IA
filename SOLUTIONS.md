# Bitácora de ejecución — Lab 3 RetailGo (TDSE 2026-2)

Este documento registra, en orden cronológico, cada decisión técnica, comando ejecutado y resultado real obtenido al desarrollar las alternativas **Construir** (A) y **Ajustar** (B) descritas en `CONTEXT.md`. Toda cifra aquí viene de una corrida real y reproducible; no hay números estimados.

## 1. Entorno de trabajo

**Fecha de inicio:** 2026-08-21

**Hardware:**
- CPU: AMD Ryzen 7 7735HS, 8 núcleos físicos / 16 hilos lógicos
- RAM: ~14 GB (14,702,026,752 bytes)
- GPU: NVIDIA GeForce RTX 3050 Laptop, 6 GB VRAM — Driver 577.00, CUDA 12.9
- SO: Windows 11 (build 10.0.26200)

**Decisión — entorno Python dedicado:** El proyecto en PyCharm tenía configurado el intérprete de otro repositorio (`admin-console-management-monorepo`), cuya ruta ya no existe en esta máquina. Se creó un `.venv` propio para este proyecto con Python 3.13.4 (`AppData/Local/Programs/Python/Python313`), para no depender de un entorno ajeno ni contaminarlo con librerías pesadas de ML.

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv
```

**Decisión — índice de paquetes:** El `pip.ini` global del usuario apunta a un índice privado de CodeArtifact (de otro entorno, no del curso) y no tiene credenciales válidas para paquetes públicos. Se usó `--index-url https://pypi.org/simple` explícitamente en cada instalación de este proyecto, sin modificar la configuración global de pip (para no afectar otros proyectos del usuario).

**Versiones exactas de las librerías usadas (verificadas con `__version__` real, no de memoria):**

| Librería | Versión |
|---|---|
| Python | 3.13.4 |
| pandas | 3.0.5 |
| numpy | 2.5.2 |
| scikit-learn | 1.9.0 |
| TensorFlow / Keras | 2.21.0 |
| PyTorch | 2.13.0+cpu |
| transformers (Hugging Face) | 5.15.1 |

**Modelo preentrenado usado en Alternativa B:** `dccuchile/bert-base-spanish-wwm-cased`, revisión/commit exacto `c4d86612f51b4f46759c8390d1798c2febe71b93` (rama `main` del repositorio en Hugging Face Hub al momento de la descarga).

## 2. Datos

**Archivo:** `data/L3_RetailGo_Lab3_Datos_y_Matriz.xlsx`, hoja `incidentes`.

Verificación real ejecutada sobre el archivo (no asumida de CONTEXT.md, sino confirmada por corrida):

```
Filas: 600, columnas: ['id_incidente', 'texto_incidente', 'categoria', 'prioridad', 'ciudad', 'canal']
categoria -> falla_pos: 120, inventario_agotado: 120, devolucion_cliente: 120,
             mantenimiento_tienda: 120, promocion_precio: 120
Duplicados exactos en texto_incidente: 45
Nulos en texto_incidente: 0
```

Coincide exactamente con lo documentado en `CONTEXT.md`.

> Nota: el repositorio también contiene `DATOS_RETAILGO.csv`, un dataset distinto de churn/abandono de clientes (columnas como `Abandono`, `Monto_Promedio_COP`). No corresponde a este laboratorio (no tiene `texto_incidente` ni `categoria`) y no se usa en ningún paso.

## 3. Preparación de datos

Script: `src/data_prep.py`.

**Decisión — proporción del split:** 70% entrenamiento / 15% validación / 15% prueba, estratificado por `categoria`, `random_state=42` en ambos cortes (primero se separa el test, luego train/val del resto). Se eligió 70/15/15 porque con solo 555 filas tras limpiar duplicados, un test más pequeño (p. ej. 10%) dejaría ~55 ejemplos de prueba, muy poco para una estimación fiable del F1 macro en 5 clases; 15% (84 filas, ~16-17 por clase) da una base algo más estable sin sacrificar demasiados datos de entrenamiento. El conjunto de prueba (`outputs/splits/test.csv`) se genera una sola vez aquí y es el mismo para Alternativa A y B.

Salida real de la ejecución:

```
Filas antes de limpiar duplicados: 600
Duplicados exactos eliminados: 45
Filas despues de limpiar duplicados: 555

Train: 387 filas (devolucion_cliente 82, falla_pos 74, inventario_agotado 82, mantenimiento_tienda 70, promocion_precio 79)
Val:    84 filas (devolucion_cliente 18, falla_pos 16, inventario_agotado 18, mantenimiento_tienda 15, promocion_precio 17)
Test:   84 filas (devolucion_cliente 18, falla_pos 16, inventario_agotado 18, mantenimiento_tienda 15, promocion_precio 17)
```

Archivos generados: `outputs/splits/{train,val,test}.csv`.

## 4. Alternativa A — Construir (TF-IDF + red densa)

Script: `src/train_alt_a.py`. Framework: TensorFlow/Keras (CPU — en Windows nativo, TensorFlow >= 2.11 no soporta GPU sin WSL2 o el plugin DirectML; para una red de 33 mil parámetros sobre 387 ejemplos, CPU es más que suficiente y evita esa complejidad adicional).

**Representación:** TF-IDF, `max_features=3000` (el vocabulario real del corpus de entrenamiento resultó en solo 188 términos, así que el límite de 3000 nunca se alcanza — no recorta información).

**Arquitectura exacta:** `Dense(128, relu) -> Dense(64, relu) -> Dropout(0.3) -> Dense(5, softmax)`, 32,773 parámetros entrenables. Optimizador Adam, pérdida `sparse_categorical_crossentropy`.

**Decisión — epochs y batch size:** 30 épocas máximo con `EarlyStopping(monitor=val_loss, patience=3, restore_best_weights=True)`, `batch_size=16`. Con solo 387 filas de entrenamiento, un batch pequeño da más actualizaciones por época y el early stopping evita sobreajustar de más si la pérdida de validación deja de mejorar; en la práctica no se activó porque el modelo convergió monótonamente durante las 30 épocas configuradas.

**Entorno de ejecución real:** CPU AMD Ryzen 7 7735HS (`platform.processor()`), dispositivo TensorFlow detectado: `CPU:0` únicamente (sin GPU).

**Resultado real (`outputs/resultados_alt_a.json`):**

| Métrica | Validación | Prueba |
|---|---|---|
| Accuracy | 1.0000 | 1.0000 |
| F1 macro | 1.0000 | 1.0000 |

- Épocas ejecutadas: 30/30 (no se activó early stopping)
- Tiempo total de entrenamiento: **5.58 segundos**

**Observación honesta (fortaleza y limitación):** El 100% de accuracy no es un indicio de que el problema esté "resuelto" en un sentido realista — es consecuencia de que el dataset académico está generado con plantillas de frase muy distintivas por categoría (p. ej. toda fila de `mantenimiento_tienda` contiene "fuga de agua... requiere revisión"; toda fila de `falla_pos` menciona POS/terminal/lector de código de barras). Con un vocabulario de apenas 188 términos, la separación entre clases es casi trivial para cualquier modelo, incluso uno tan simple como este. **Fortaleza real de este enfoque:** costo de entrenamiento casi nulo (menos de 6 segundos en CPU, sin dependencias externas ni licencias) y total transparencia sobre qué "aprendió" el modelo (pesos de un vocabulario TF-IDF explícito). **Limitación real:** esta arquitectura no tiene ninguna noción de significado más allá de las palabras exactas del vocabulario de entrenamiento; frente a mensajes reales de tiendas, con errores de tipeo, sinónimos o frases fuera de las plantillas usadas para generar estos datos, es previsible que el desempeño caiga de forma significativa. Esta cifra de 100% debe leerse como un techo optimista propio del dataset sintético, no como una proyección de desempeño en producción.

## 5. Alternativa B — Ajustar (fine-tuning BETO)

**Modelo base:** `dccuchile/bert-base-spanish-wwm-cased` (BETO), ~110M parámetros.

**Método de ajuste declarado:** fine-tuning completo — se actualizan todos los pesos del modelo preentrenado, sin congelar ninguna capa, más una cabeza de clasificación lineal nueva de 5 salidas agregada encima. Framework: PyTorch + Hugging Face `transformers` (`Trainer`).

**Decisión — CPU en vez de GPU:** aunque la máquina tiene una GPU NVIDIA RTX 3050 (6 GB, driver CUDA 12.9), la descarga de la build de PyTorch con soporte CUDA (que incluye las librerías NVIDIA cuBLAS/cuDNN, ~4-5 GB en total) avanzaba a ~0.87 MB/s por la conexión disponible; a ese ritmo habría tomado 45-60+ minutos adicionales solo para descargar. Dado que el conjunto de entrenamiento es pequeño (387 ejemplos, textos de máximo 25 palabras), se estimó que el fine-tuning completo en CPU tomaría pocos minutos, mucho menos que la descarga pendiente. Se decidió instalar la build CPU-only de PyTorch (~200 MB) y entrenar en CPU. Esto en sí mismo es evidencia real para el informe: en este entorno concreto, poner en marcha Ajustar con GPU tiene un costo de infraestructura (tiempo de descarga/instalación) no trivial, incluso antes de empezar a entrenar.

**Hiperparámetros:** `max_length=64` tokens (los textos tienen máximo 25 palabras, por lo que 64 subtokens de WordPiece son más que suficientes sin truncar), `batch_size=16`, `learning_rate=2e-5` (valor estándar recomendado para fine-tuning de BERT), 4 épocas.

Script: `src/train_alt_b.py`.

**Incidencias de red durante la descarga:** la conexión se cortó dos veces mientras se bajaban los pesos de BETO (una vez a los 45.8 MB de 439.6 MB, otra vez al 77% de una segunda variante del archivo por timeout de lectura). En ambos casos `huggingface_hub` reanudó automáticamente la descarga sin intervención manual. Se documenta porque es evidencia real de que, en este entorno concreto, poner en marcha Ajustar tiene una dependencia de infraestructura externa (conexión estable a internet, disponibilidad del hub de Hugging Face) que Construir no tiene.

**Resultado real (`outputs/resultados_alt_b.json`):**

| Métrica | Validación | Prueba |
|---|---|---|
| Accuracy | 1.0000 | 1.0000 |
| F1 macro | 1.0000 | 1.0000 |

- Épocas ejecutadas: 4/4
- Dispositivo: CPU (AMD Ryzen 7 7735HS), `fp16=False`, `torch==2.13.0+cpu`
- Tiempo total de entrenamiento: **299.59 segundos (~5 minutos)**

**Observación honesta (qué reutiliza el modelo preentrenado vs. qué depende de los datos propios):** BETO llega ya sabiendo español (sintaxis, semántica general, relaciones entre palabras) porque fue preentrenado sobre un corpus masivo; por eso converge muy rápido (pérdida de entrenamiento cae de 1.36 a 0.03 en solo 4 épocas, ~100 pasos) y alcanza 100% de F1 macro desde la segunda época. Lo que sigue dependiendo enteramente de los datos propios de RetailGo es la cabeza de clasificación de 5 salidas, que se inicializa desde cero y solo aprende a mapear las representaciones internas de BETO a las categorías del negocio. Al igual que en Alternativa A, el 100% de accuracy es inflado por lo templado del dataset sintético (ver sección 4) — no es evidencia de que BETO "entienda" mejor los incidentes reales de tienda, solo de que el problema tal como está planteado aquí es fácil para cualquier modelo con acceso al vocabulario de las plantillas.

## 6. Tabla comparativa final

| Aspecto | A — Construir | B — Ajustar |
|---|---|---|
| Representación / modelo base | TF-IDF (vocabulario real 188 términos, límite 3000) + red densa propia | BETO (`dccuchile/bert-base-spanish-wwm-cased`), fine-tuning completo |
| Parámetros entrenables | 32,773 | ~110,000,000 |
| Framework | TensorFlow/Keras | PyTorch + Hugging Face Transformers |
| Dependencias externas | Ninguna (todo se entrena desde cero localmente) | Descarga obligatoria de ~440 MB de pesos preentrenados desde Hugging Face Hub |
| Épocas | 30 (early stopping configurado, no se activó) | 4 |
| Batch size | 16 | 16 |
| Procesador usado | CPU (AMD Ryzen 7 7735HS) | CPU (misma máquina; había GPU RTX 3050 disponible pero no se usó por el tiempo que tomaba descargar la build de PyTorch con CUDA en esta conexión) |
| Tiempo de entrenamiento | **5.58 segundos** | **299.59 segundos** (~54x más que A) |
| Accuracy validación | 1.0000 | 1.0000 |
| F1 macro validación | 1.0000 | 1.0000 |
| Accuracy prueba | 1.0000 | 1.0000 |
| F1 macro prueba | 1.0000 | 1.0000 |

**Nota importante para la comparación final (a decidir por el equipo, no por Claude Code):** en accuracy y F1 macro ambas alternativas empatan en el techo (100%), así que estas métricas no aportan ningún criterio de desempate en este dataset — la razón es que el dataset académico está generado con plantillas de frase muy distintivas por categoría (sección 4), lo que lo hace igual de fácil de separar para un modelo simple que para uno grande y preentrenado. Con esta evidencia real, cualquier afirmación de que una alternativa es "mejor" que la otra debe apoyarse en otro criterio explícito, por ejemplo:

- **Si el criterio es costo/tiempo/infraestructura:** Construir es contundentemente más barato — entrena en segundos, sin GPU, sin descargas, sin dependencias externas, con un modelo de 3,300x menos parámetros.
- **Si el criterio es robustez esperada ante lenguaje real y variado** (errores de tipeo, sinónimos, frases fuera de las plantillas de este dataset): ninguna de las dos corridas aquí lo demuestra, porque el dataset de prueba comparte las mismas plantillas que el de entrenamiento. BETO trae conocimiento general del español que en teoría debería generalizar mejor fuera de las plantillas, pero esta ejecución no es evidencia directa de eso — haría falta un conjunto de prueba con texto genuinamente distinto al de entrenamiento para medirlo.

Esta comparación final, con el criterio que el equipo priorice, se completa en el documento ejecutivo (`Lab3_RetailGo_Base.docx`) y la matriz Construir/Comprar/Ajustar — no aquí.

## 7. Archivos de evidencia generados

- `outputs/splits/{train,val,test}.csv` — partición reproducible de los datos.
- `outputs/resultados_alt_a.json`, `outputs/resultados_alt_b.json` — métricas y metadatos crudos de cada corrida.
- `outputs/train_alt_b_log.txt` — log completo de la corrida de fine-tuning de BETO.
- `src/data_prep.py`, `src/train_alt_a.py`, `src/train_alt_b.py` — scripts reproducibles (mismo `random_state=42` en todas las etapas con aleatoriedad).
