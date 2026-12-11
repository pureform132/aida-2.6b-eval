"""Celdas del notebook de entrenamiento LFM2.5-2.6B + QLoRA (Colab T4).

CELLS es una lista de tuplas (tipo, texto): el ensamblador del notebook las convierte
en celdas del .ipynb ("md" -> Markdown, "code" -> código Python).
"""

CELLS = [
    # ------------------------------------------------------------------ 1 · md
    ("md", r'''
# 🧠 Fine-tuning de personalidad · LFM2.5-2.6B + QLoRA (T4 gratis)

Entrena **LiquidAI/LFM2.5-2.6B** con **QLoRA 4-bit** (Unsloth) sobre 131 ejemplos de conversación, para que responda con la personalidad de AIDA. Todo corre dentro de Google Colab: no se instala nada en tu computadora.

## Paso 1 · Abre el notebook
1. Entra a [Google Colab](https://colab.research.google.com) con tu cuenta de Google.
2. Sube o abre este notebook (`Archivo → Subir notebook`).

## Paso 2 · Conecta la GPU T4 (gratis)
1. Menú **Entorno de ejecución → Cambiar tipo de entorno**.
2. En *Acelerador de hardware* elige **GPU T4**.
3. Pulsa **Guardar** y luego **Conectar** (arriba a la derecha).
4. Si la celda de configuración imprime `GPU_OK Tesla T4`, vas bien. Si imprime `GPU_FALTA`, repite estos pasos y reconecta.

## Paso 3 · Ejecuta en orden
- **Entorno de ejecución → Ejecutar todas** (o Shift+Enter celda por celda, de arriba abajo).
- La instalación tarda 2-3 minutos. Si Colab avisa que hace falta **reiniciar el entorno**, hazlo y corre de nuevo desde la primera celda.
- En `CONFIG` (tercera celda) puedes cambiar épocas, learning rate, etc. sin tocar el resto del código.
- Para usar **tu propio dataset**: súbelo con el icono de carpeta 📁 como `/content/dataset.jsonl` antes de correr la celda de datos; si el archivo ya existe, no se descarga nada.

## Qué se guarda
| Artefacto | Ruta en Colab | Tamaño |
|---|---|---|
| Adaptador LoRA | `/content/aida_lora` | ~110 MB |
| Modelo mergeado 16-bit | `/content/aida_merged16` | ~5.4 GB |
| GGUF q4_k_m (opcional) | `/content/aida_gguf` | ~1.7 GB |

⚠️ `/content` se borra al desconectar el entorno: descarga o guarda en Drive lo que quieras conservar.

⏱️ Tiempo estimado: ~15 minutos por ciclo completo (carga del modelo incluida).
'''),

    # ------------------------------------------------------------- 2 · code
    ("code", r'''
# Celda 2 · Dependencias
# Instala Unsloth (arrastra torch, transformers, trl, peft, datasets, accelerate y bitsandbytes).
# Gradio NO se instala aquí: lo hace el módulo de interfaz.
import subprocess
import sys
import time

t0 = time.time()
resultado = subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "unsloth"],
    capture_output=True,
    text=True,
)
if resultado.returncode != 0:
    print("ERROR_INSTALACION: pip falló. Últimas líneas del mensaje:")
    print((resultado.stderr or resultado.stdout)[-2000:])
    print("Sugerencia: reinicia el entorno (Entorno de ejecución → Desconectar y eliminar entorno) y vuelve a intentar.")
else:
    print(f"INSTALACION_OK {time.time() - t0:.0f}s")

# Comprobación rápida de versiones (no rompe nada si un import falla)
try:
    import torch
    import unsloth
    print("TORCH", torch.__version__, "| CUDA", torch.version.cuda, "| UNSLOTH", getattr(unsloth, "__version__", "?"))
except Exception as err:
    print("AVISO_IMPORT:", err)
'''),

    # ------------------------------------------------------------- 3 · code
    ("code", r'''
# Celda 3 · Configuración global
# Edita CONFIG si quieres cambiar hiperparámetros: el resto del notebook lo lee de aquí.
import torch

MODELO = "LiquidAI/LFM2.5-2.6B"

# Rutas dentro de Colab (/content se borra al desconectar el entorno)
RUTA_DATASET = "/content/dataset.jsonl"
RUTA_ADAPTER = "/content/aida_lora"       # adaptador LoRA (~110 MB)
RUTA_MERGED16 = "/content/aida_merged16"  # modelo mergeado 16-bit (~5.4 GB)
RUTA_GGUF = "/content/aida_gguf"          # GGUF opcional

# Dataset público de 131 ejemplos (personalidad de AIDA)
URL_DATASET = "https://raw.githubusercontent.com/pureform132/aida-2.6b-eval/main/dataset.jsonl"

CONFIG = {
    # --- modelo y LoRA ---
    "max_seq_length": 1024,   # longitud máxima de secuencia (la T4 no da para más)
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "random_state": 3407,
    # --- entrenamiento (receta verificada en T4) ---
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 8,
    "learning_rate": 2e-4,
    "warmup_steps": 30,
    "lr_scheduler_type": "linear",
    "logging_steps": 1,
    "save_steps": 40,
    "optim": "adamw_8bit",
    # --- guardado ---
    "guardar_merged16": True,  # el 16-bit mergeado va SIEMPRE antes que el GGUF
    "guardar_gguf": False,     # el GGUF puede no terminar en el runtime de la T4
}

# Comprobación de GPU: no confíes en la interfaz de Colab, compruébalo aquí
if torch.cuda.is_available():
    print("GPU_OK", torch.cuda.get_device_name(0))
else:
    print("GPU_FALTA → Entorno de ejecución > Cambiar tipo de entorno > GPU T4 > Guardar, y reconecta.")

print("MODELO:", MODELO)
print("CONFIG:", CONFIG)
'''),

    # ------------------------------------------------------------- 4 · code
    ("code", r'''
# Celda 4 · Carga del modelo en 4-bit + adaptadores LoRA
import gc
import time

import torch
from unsloth import FastLanguageModel

# Si ya había un modelo cargado en esta sesión, libéralo antes (la T4 tiene 15 GB de VRAM)
for nombre in ("model", "tokenizer"):
    globals().pop(nombre, None)
gc.collect()
torch.cuda.empty_cache()

t0 = time.time()
model, tokenizer = FastLanguageModel.from_pretrained(
    MODELO,
    max_seq_length=CONFIG["max_seq_length"],
    dtype=torch.float16,   # la T4 no soporta bf16
    load_in_4bit=True,    # QLoRA: el modelo base vive cuantizado en 4 bits
)
model = FastLanguageModel.get_peft_model(
    model,
    r=CONFIG["lora_r"],
    lora_alpha=CONFIG["lora_alpha"],
    lora_dropout=CONFIG["lora_dropout"],
    use_gradient_checkpointing="unsloth",
    random_state=CONFIG["random_state"],
)

entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"MODELO_LISTO {time.time() - t0:.0f}s | params_entrenables={entrenables:,}")
'''),

    # ------------------------------------------------------------- 5 · code
    ("code", r'''
# Celda 5 · Dataset
# Usa /content/dataset.jsonl si ya existe (por ejemplo, uno propio subido a Colab);
# si no existe, descarga el dataset público de AIDA desde GitHub.
import os

from datasets import load_dataset

def descargar(url, destino):
    try:
        import requests  # viene preinstalado en Colab
        respuesta = requests.get(url, timeout=60)
        respuesta.raise_for_status()
        contenido = respuesta.content
    except Exception as err:
        print("REQUESTS_FALLÓ, probando urllib:", err)
        from urllib.request import urlopen
        with urlopen(url, timeout=60) as respuesta:
            contenido = respuesta.read()
    with open(destino, "wb") as archivo:
        archivo.write(contenido)

if not os.path.exists(RUTA_DATASET):
    print("DESCARGANDO_DATASET", URL_DATASET)
    descargar(URL_DATASET, RUTA_DATASET)
else:
    print("DATASET_LOCAL", RUTA_DATASET)

ds = load_dataset("json", data_files=RUTA_DATASET, split="train")

def a_texto(ejemplo):
    # Formato normal: {"messages": [{"role": ..., "content": ...}, ...]} → plantilla de chat del modelo
    if ejemplo.get("messages"):
        return {"text": tokenizer.apply_chat_template(ejemplo["messages"], tokenize=False, add_generation_prompt=False)}
    # Formato alternativo: {"text": "..."} ya renderizado
    return {"text": (ejemplo.get("text") or "").strip()}

ds = ds.map(a_texto)
ds = ds.filter(lambda ejemplo: isinstance(ejemplo["text"], str) and ejemplo["text"].strip())
if len(ds) == 0:
    raise ValueError("El dataset quedó vacío: revisa que dataset.jsonl tenga líneas con 'messages' o 'text'.")

largos = [len(tokenizer(texto)["input_ids"]) for texto in ds["text"]]
print("EJEMPLOS", len(ds))
print("TOKENS min", min(largos), "| max", max(largos), "| recortados a", CONFIG["max_seq_length"], ":", sum(1 for n in largos if n > CONFIG["max_seq_length"]))
print("--- muestra del primer ejemplo renderizado ---")
print(ds[0]["text"][:400])
'''),

    # ------------------------------------------------------------- 6 · code
    ("code", r'''
# Celda 6 · Entrenamiento (SFTTrainer) + guardado
# Referencia en T4: 131 ejemplos × 8 épocas = 264 pasos en ~4 min (loss 4.1 → 0.83).
import time

from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

class ProgresoCorto(TrainerCallback):
    # Imprime una línea corta cada 10 pasos para que el avance sobreviva a la salida truncada
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs and state.global_step and state.global_step % 10 == 0:
            print(f"PROGRESO paso={state.global_step}/{state.max_steps} loss={logs['loss']:.3f}", flush=True)

comunes = dict(
    dataset_text_field="text",
    per_device_train_batch_size=CONFIG["per_device_train_batch_size"],
    gradient_accumulation_steps=CONFIG["gradient_accumulation_steps"],
    num_train_epochs=CONFIG["num_train_epochs"],
    learning_rate=CONFIG["learning_rate"],
    fp16=True,
    optim=CONFIG["optim"],
    warmup_steps=CONFIG["warmup_steps"],
    lr_scheduler_type=CONFIG["lr_scheduler_type"],
    logging_steps=CONFIG["logging_steps"],
    save_steps=CONFIG["save_steps"],
    output_dir=RUTA_ADAPTER,
    report_to="none",
)
try:
    args = SFTConfig(max_length=CONFIG["max_seq_length"], **comunes)
except TypeError:
    # Versiones antiguas de TRL usan max_seq_length en vez de max_length
    args = SFTConfig(max_seq_length=CONFIG["max_seq_length"], **comunes)

trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args)
trainer.add_callback(ProgresoCorto())

pasos = len(trainer.get_train_dataloader()) * int(CONFIG["num_train_epochs"])
print(f"TRAIN_START pasos≈{pasos} ejemplos={len(ds)} épocas={CONFIG['num_train_epochs']}", flush=True)

t0 = time.time()
stats = trainer.train()
minutos = (time.time() - t0) / 60
loss = getattr(stats, "training_loss", None)
loss_txt = f"{loss:.4f}" if loss is not None else "?"
print(f"TRAIN_DONE loss={loss_txt} tiempo={minutos:.1f}min pasos={stats.global_step}", flush=True)

# --- Guardado ---
model.save_pretrained(RUTA_ADAPTER)
tokenizer.save_pretrained(RUTA_ADAPTER)
print("ADAPTER_GUARDADO", RUTA_ADAPTER)

if CONFIG["guardar_merged16"]:
    model.save_pretrained_merged(RUTA_MERGED16, tokenizer, save_method="merged_16bit")
    print("MERGED16_GUARDADO", RUTA_MERGED16)

if CONFIG["guardar_gguf"]:
    try:
        model.save_pretrained_gguf(RUTA_GGUF, tokenizer, quantization_method="q4_k_m")
        print("GGUF_GUARDADO", RUTA_GGUF)
    except Exception as err:
        print("GGUF_NO_TERMINÓ (el merged16 ya está guardado):", err)
'''),

    # ------------------------------------------------------------------ 7 · md
    ("md", r'''
## ✅ Siguiente paso: abre la interfaz

El adaptador ya está en `/content/aida_lora` y el modelo mergeado 16-bit en `/content/aida_merged16`.

- Abre el notebook/módulo de **interfaz** del proyecto para chatear con el modelo entrenado (Gradio) y comparar el antes/después.
- La interfaz carga el adaptador desde `/content/aida_lora`: no hace falta volver a entrenar.
- Si quieres conservar los artefactos antes de desconectar: guárdalos en Drive o descárgalos (⚠️ `/content` se borra al reiniciar el entorno).

Si algo falló a mitad del entrenamiento (por ejemplo, se agotó la cuota gratuita de GPU), reconecta más tarde y corre otra vez desde la celda 1: el dataset y el modelo se vuelven a descargar solos.
'''),
]
