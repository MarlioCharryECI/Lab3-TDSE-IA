# Contexto del proyecto para Claude Code

Este archivo resume todo lo necesario para continuar el Laboratorio 3 del curso TDSE 2026-2, caso RetailGo, dentro de PyCharm. Léelo completo antes de escribir o ejecutar cualquier código.

## Quiénes somos

Curso Transformación Digital y Sistemas Empresariales, TDSE 2026-2, Escuela Colombiana de Ingeniería Julio Garavito.

Estudiantes responsables del trabajo, Marlio José Charry Espitia y Daniel Felipe Hueso Rueda.

Profesor, César René Beltrán Sotelo.

## La misión del laboratorio

RetailGo recibe todos los días mensajes de sus tiendas sobre agotados, fallas de punto de venta, devoluciones, inconsistencias de precio o promoción, y mantenimiento. Hoy esos mensajes se clasifican y se enrutan manualmente, lo que consume tiempo y produce reasignaciones.

La pregunta ejecutiva que debemos responder es si, para clasificar y enrutar estos incidentes, RetailGo debería construir un modelo de clasificación de texto desde cero, comprar un servicio gestionado, o ajustar un modelo preentrenado mediante fine-tuning o transferencia de aprendizaje.

El trabajo técnico en PyCharm debe producir evidencia real para responder esa pregunta, no solo un notebook que entrene un modelo. Cada número que aparezca en el informe final tiene que salir de una ejecución real y poder repetirse.

## Qué ya está resuelto y qué falta

Ya avanzamos varias partes del laboratorio en un documento aparte llamado Lab3_RetailGo_Base.docx, que el equipo ya tiene. Ahí quedaron resueltos el paso de comprender el problema, el análisis exploratorio de los datos, y la alternativa de comprar un servicio externo, usando el escenario académico que trae el archivo de datos.

Lo que falta, y es el trabajo que le corresponde a Claude Code en PyCharm, es ejecutar de verdad las dos alternativas técnicas, entrenar una red neuronal propia como línea base y ajustar un modelo preentrenado, registrar sus métricas y tiempos reales, y dejar todo documentado y reproducible para completar las secciones que en el Word quedaron marcadas como pendientes.

## Los datos

El archivo de datos se llama L3_RetailGo_Lab3_Datos_y_Matriz.xlsx y tiene varias hojas. La que interesa para entrenar es la hoja incidentes, con estas columnas.

id_incidente es el identificador del registro y no debe usarse como variable de entrada.

texto_incidente es el mensaje en lenguaje natural enviado por una tienda y es la entrada principal del modelo.

categoria es la variable objetivo, con cinco valores posibles, inventario_agotado, falla_pos, devolucion_cliente, promocion_precio y mantenimiento_tienda.

prioridad, ciudad y canal son columnas de contexto. No deben incluirse como entrada del modelo salvo que se justifique explícitamente por qué se necesitan.

Ya revisamos el archivo y estos son los hechos confirmados sobre los datos. Hay 600 registros en total, perfectamente balanceados con 120 registros en cada una de las cinco categorías. No hay textos vacíos. Sí hay 45 textos duplicados exactos en texto_incidente que deben eliminarse antes de entrenar, dejando un registro de cuántas filas quedaron después de la limpieza.

Coloca el archivo Excel en una carpeta de datos del proyecto, por ejemplo data, y ajusta la ruta en el código según corresponda.

## Alternativa A, Construir

El objetivo es entrenar una red neuronal relativamente pequeña desde cero, no el modelo más sofisticado posible, sino una línea base propia que muestre qué exige construir conocimiento desde los datos de RetailGo.

El enfoque acordado usa vectorización TF-IDF del texto, con un máximo aproximado de 3.000 características, seguida de una red densa con una capa de 128 unidades y otra de 64 unidades con activación ReLU, una capa de dropout de 0.3, y una salida softmax para clasificación multiclase. Si Claude Code propone un enfoque distinto, debe justificarlo y mantenerlo igual de simple.

La evidencia mínima que hay que dejar registrada es la representación de texto usada, la arquitectura exacta con capas y activaciones, las épocas, el batch size, el tipo de procesador usado y el tiempo total de entrenamiento, el accuracy y el F1 macro sobre validación y sobre prueba, y una observación final sobre la fortaleza y la limitación principal de este enfoque.

## Alternativa B, Ajustar

El objetivo es usar un modelo preentrenado en español o multilingüe y ajustarlo a esta tarea, en vez de entrenar desde cero.

El modelo propuesto es BETO, que corresponde a dccuchile/bert-base-spanish-wwm-cased, con distilbert-base-multilingual-cased como alternativa si BETO no funciona bien en el entorno disponible. Se puede hacer fine-tuning completo, congelar parte del modelo y entrenar solo una cabeza de clasificación, o usar embeddings preentrenados con una capa clasificadora encima. Cualquiera que sea la elección, debe quedar declarada con precisión, no basta con decir que se usó transferencia de aprendizaje.

La evidencia mínima que hay que dejar registrada es el nombre y la versión exacta del modelo base, el método de ajuste usado, la infraestructura disponible incluyendo si hubo GPU y cuánta memoria, las épocas, el batch size y el tiempo total de entrenamiento, el accuracy y el F1 macro sobre el mismo conjunto de prueba que se usó en Construir, y una observación sobre qué conocimiento parece reutilizar el modelo preentrenado frente a lo que sigue dependiendo de los datos propios de RetailGo.

## Reglas que no se pueden romper

El conjunto de prueba no se toca durante el entrenamiento de ninguna alternativa. Se separa una sola vez al principio y se guarda aparte.

Construir y Ajustar deben evaluarse sobre exactamente el mismo conjunto de prueba, para que la comparación entre alternativas sea justa.

La partición de los datos debe ser estratificada por categoria y usar una semilla fija, random_state igual a 42, en todas las etapas donde se necesite aleatoriedad.

Los 45 duplicados de texto_incidente se eliminan antes de particionar los datos.

prioridad, ciudad y canal no se usan como entrada del modelo salvo que se documente por escrito una razón concreta para incluir alguna.

Ningún número de desempeño, tiempo o costo puede inventarse o estimarse a ojo. Todo tiene que salir de una corrida real que se pueda repetir.

El entorno real usado debe quedar documentado, incluyendo si se corrió en CPU o GPU, las versiones de las librerías principales, y el tiempo de entrenamiento de cada alternativa. Esto es evidencia obligatoria del laboratorio, no un detalle opcional.

El objetivo no es perseguir el mejor modelo posible ni el más complejo. Es mostrar de forma honesta qué exige cada alternativa en tiempo, recursos y resultado.

No se debe afirmar que una alternativa es mejor que otra sin decir qué criterio se está priorizando y qué evidencia respalda esa afirmación. Esa comparación final la hace el equipo, no Claude Code por su cuenta.

## Qué debe quedar al final de este trabajo en PyCharm

Un notebook o script reproducible que corra las dos alternativas de principio a fin, desde la carga del Excel hasta las métricas finales.

Una tabla simple con las métricas y los tiempos de cada alternativa, lista para copiar al documento ejecutivo.

Un registro claro del entorno usado, para completar la sección de reproducibilidad del laboratorio.

Con esos resultados reales, el equipo volverá a completar el documento Lab3_RetailGo_Base.docx en las secciones que quedaron marcadas como pendientes, y a llenar la matriz Construir, Comprar y Ajustar, y la plantilla de resultados ponderada.

## Cómo debe comunicarse Claude Code durante el trabajo

Este es un laboratorio académico y el equipo tiene que poder explicar y defender cada decisión frente a un comité. Por eso, cada vez que Claude Code tome una decisión técnica, como elegir hiperparámetros, el tipo de partición, o el método de ajuste, debe explicar en lenguaje simple por qué la tomó, no solo mostrar el código. El objetivo es que el equipo entienda el experimento, no que reciba una caja negra ya resuelta.