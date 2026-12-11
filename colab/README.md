# AIDA · Fine-tuning de personalidad de LFM2.5-2.6B en Google Colab

Este proyecto genera `AIDA_LFM_Finetune_Colab.ipynb`, un notebook de Google Colab que
hace el fine-tuning de personalidad de **LFM2.5-2.6B** con **QLoRA usando Unsloth** en una
**T4 gratuita**, y trae una **interfaz Gradio** para chatear con el modelo, una sección de
**evaluación** y el **guardado** del adapter, del modelo fusionado en 16 bits y del GGUF.

Todo corre dentro de Colab: no se descarga nada al PC. Los archivos que produce el
entrenamiento viven en `/content` (la máquina de Colab) y, si quieres conservarlos, se
copian a tu Google Drive.

## Contenido del notebook

1. Instalación de Unsloth y dependencias.
2. Configuración (hiperparámetros, rutas y nombres del modelo).
3. Carga del modelo base en 4 bits (QLoRA).
4. Dataset de personalidad.
5. Entrenamiento.
6. Interfaz Gradio para chatear con el modelo afinado.
7. Evaluación.
8. Guardado (adapter, merged 16-bit, GGUF) y copia opcional a Drive.

## Cómo abrirlo en Colab

**Opción A · desde GitHub** (si el repo es público):
- Abre `https://colab.research.google.com/github/<usuario>/<repo>/blob/main/<ruta>/AIDA_LFM_Finetune_Colab.ipynb`
  en el navegador, o
- entra a <https://colab.research.google.com>, pestaña **GitHub**, pega la URL del repo
  (o busca la ruta del notebook) y ábrelo.

**Opción B · desde Drive**:
- Sube `AIDA_LFM_Finetune_Colab.ipynb` a tu Google Drive.
- En Colab: **Archivo → Abrir cuaderno → Google Drive** y elige el archivo
  (o haz doble clic en Drive si Colab está asociado).

## Conectar la T4

1. Menú **Entorno de ejecución → Cambiar tipo de entorno de ejecución**.
2. En *Acelerador por hardware* elige **GPU** y en *Tipo de GPU* elige **T4**.
3. **Guardar** y ejecuta una celda con `!nvidia-smi` (o la celda de instalación) para
   confirmar que la GPU está conectada.

Notas: la T4 gratis da ~15 GB de VRAM (14.56 usables), ~12 GB de RAM, ~113 GB de disco y
**no** soporta bf16 (el notebook usa fp16). Cada sesión dura como máximo unas 12 horas y
hay desconexión por inactividad; el cupo de GPU gratis es aparte y, cuando se agota,
aparece el aviso *No se puede conectar con el backend de GPU*. **Cambiar el tipo de
entorno reinicia la máquina virtual y borra `/content`**: no lo hagas a mitad de un
entrenamiento.

## Flujo paso a paso

1. **Entrenar**: abre el notebook, conecta la T4 y ejecuta las celdas de arriba hacia
   abajo. La primera vez instala dependencias (2–3 min); después acepta los valores por
   defecto de la configuración y deja correr el entrenamiento. La celda imprime la loss
   y guarda checkpoints en `/content` cada cierto número de pasos (mira el panel de
   archivos de Colab).
2. **Chatear en la interfaz**: al terminar el entrenamiento, la celda *Interfaz* escribe
   `/content/app_gradio.py` y lanza Gradio. Abre el enlace que imprime, escribe tus
   mensajes y comprueba si la personalidad quedó bien antes de guardar nada.
3. **Evaluar**: ejecuta las celdas de evaluación para ver cómo responde el modelo en las
   categorías de prueba (identidad, instrucciones, calidad de respuesta…).
4. **Guardar**: ejecuta las celdas de guardado para exportar:
   - el **adapter LoRA** (~110 MB), suficiente para seguir entrenando o cargar el modelo
     en 4 bits;
   - el **modelo fusionado en 16 bits** (~5.4 GB), el formato más útil para convertir;
   - el **GGUF** `q4_k_m` (para llama.cpp / Ollama, si alcanza el tiempo de sesión).
   Si quieres conservarlos, monta Drive o descárgalos desde el panel de archivos de
   Colab antes de cerrar la sesión.

## Tiempos esperados

Con el dataset por defecto (131 ejemplos) y una configuración típica de 8 épocas
(≈ 264 pasos):

| Paso | Tiempo aproximado |
|---|---|
| `pip install unsloth` (runtime nuevo) | 2–3 min |
| Cargar el modelo en 4 bits | 2–3 min |
| Entrenamiento (264 pasos en T4) | 3–5 min (≈1.2 pasos/s) |
| **Ciclo completo** (instalar → entrenar) | **~15 min** |
| Merged 16-bit | 1–2 min |
| GGUF `q4_k_m` | varios minutos, puede no terminar en la sesión |

## Hiperparámetros

La celda de configuración los reúne; estos son los que más importan:

- **`max_seq_length`**: longitud máxima de cada ejemplo en tokens (1024 por defecto).
  Más largo = más VRAM; si tus diálogos son cortos, 512 acelera.
- **`num_train_epochs` (épocas)**: cuántas veces pasa el dataset completo. Con pocos
  ejemplos conviene 6–10; con datasets grandes, 2–3.
- **`learning_rate`**: qué tan rápido aprende (2e-4 es el valor típico de LoRA). Muy alto
  desestabiliza; muy bajo no cambia la personalidad.
- **`lora_r` y `lora_alpha` (LoRA)**: `lora_r` es la "capacidad" de los adaptadores
  (16 por defecto) y `lora_alpha` su fuerza (`alpha ≈ 2·r`). Subir `lora_r` entrena más
  cosas y usa más memoria; para personalidad, 16 suele bastar.
- **`lora_dropout`**: regularización (0.05). Sube si el modelo memoriza demasiado.
- **`per_device_train_batch_size`**: ejemplos por paso en la T4 (1). No lo subas con
  2.6B en 15 GB.
- **`gradient_accumulation_steps`**: acumula gradientes para simular un batch mayor
  (batch efectivo = batch × acumulación). 4 → batch efectivo 4.
- **`warmup_steps`**: pasos iniciales con learning rate creciente para arrancar suave (30).
- **`lr_scheduler_type`**: forma del learning rate (`linear`: baja hasta cero).
- **`optim`**: optimizador; `adamw_8bit` ahorra memoria en la T4.
- **`fp16`**: precisión de entrenamiento, fija en el notebook (la T4 no soporta bf16).
- **`save_steps` / `logging_steps`**: cada cuántos pasos guardar checkpoint / imprimir loss.
- **`load_in_4bit`** (en la carga del modelo): QLoRA: el modelo base vive cuantizado en
  4 bits y solo los adaptadores se entrenan en precisión completa. Es lo que hace posible
  entrenar en 15 GB.
- **`guardar_merged16` / `guardar_gguf`**: qué exportar al final. El mergeado 16-bit va
  siempre antes que el GGUF; el GGUF viene apagado porque puede no terminar en la T4.

## Consejos si el dataset es pequeño

El dataset por defecto es el de **personalidad de AIDA del repo `aida-2.6b-eval`, con
131 ejemplos**.

- **Mínimo ~100 ejemplos** para que el anclaje de identidad y nombre se quede; con 75 el
  modelo tiende a renombrarse.
- **Varía longitud y tema** de las respuestas, e incluye el nombre en muchas formas
  ("AIDA", "soy AIDA", "AIDA, la agente de Cesar"…). Revisa que todas las respuestas del
  asistente estén en **español** y en **primera persona** ("yo"): el modelo base se
  escapa al inglés con facilidad.
- Si quieres más señal sin más ejemplos, puedes **encadenar** diálogos semilla en
  ejemplos multi-turno (131 semillas → miles de ejemplos), pero entonces **baja las
  épocas** (2) para no repetir en exceso cada respuesta.
- **Vigila la loss** y, sobre todo, la **evaluación**: una personalidad muy fuerte puede
  comerse la capacidad de seguir instrucciones. Si pasa, mezcla ejemplos de capacidad o
  baja el peso de la personalidad.
- Si quieres "hornear" la persona en los pesos, **no metas un system prompt** en los
  ejemplos; la persona se aprende de las respuestas del asistente.
- Usa la **interfaz Gradio** para probar antes de exportar y no guardes un adapter que no
  te gustó: vuelve a entrenar, es barato (~15 min).

## Regenerar el notebook

`build_notebook.py` arma el `.ipynb` juntando `cells_train.py`, `app_gradio.py` y
`cells_eval_save.py`:

```bash
python build_notebook.py
# imprime: NOTEBOOK_OK <ruta> <n_celdas>
```

Si falta alguna pieza, el script se detiene con un mensaje de error claro indicando cuál.
