"""Interfaz Gradio para el cuaderno de fine-tuning de LFM2.5-2.6B en Colab.

Este módulo se importa DESPUÉS de las celdas que cargan el modelo con Unsloth
(dejan `model`, `tokenizer` (o `tok`), `CONFIG` y `ds` en el cuaderno). Ofrece
tres pestañas:

* **Chat**     – conversa con el modelo que está en memoria y permite cargarlo
                 desde /content/aida_lora si todavía no lo está.
* **Entrenar** – ajusta épocas, learning rate y r, entrena en un hilo aparte
                 (la interfaz sigue viva) y al terminar permite guardar el
                 adapter, el modelo fusionado 16-bit o el GGUF.
* **Evaluar**  – corre una mini-suite de 6 preguntas fijas y muestra una tabla
                 con las respuestas y una comprobación automática aproximada.

Uso típico en una celda de Colab::

    from app_gradio import launch
    launch()   # abre la interfaz con enlace público (share=True)

Todo lo que la app escribe vive dentro de ``/content``. Los errores se muestran
en español y nunca como traceback crudo en la interfaz: el detalle técnico
completo se imprime en la consola de Colab para poder depurar.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import traceback

import gradio as gr

__all__ = ["build_app", "launch"]

# ---------------------------------------------------------------------------
# Constantes: modelo, rutas y límites
# ---------------------------------------------------------------------------
MODELO_BASE = "LiquidAI/LFM2.5-2.6B"
MAX_SECUENCIA = 1024  # longitud máxima con la que se cargó el modelo en el cuaderno

RUTA_ADAPTER = "/content/aida_lora"
RUTA_MERGED = "/content/aida_merged16"
RUTA_GGUF = "/content/aida_gguf"
RUTA_DATASET = "/content/dataset.jsonl"
RUTA_CHECKPOINTS = "/content/aida_checkpoints"

MAX_TOKENS_MINIMO = 32
MAX_TOKENS_MAXIMO = 1024
MAX_TOKENS_POR_DEFECTO = 256

# Estilo mínimo: la interfaz se ve más limpia sin el pie de Gradio.
_CSS = """
.gradio-container {max-width: 1100px !important;}
footer {display: none !important;}
"""

# ---------------------------------------------------------------------------
# Estado compartido entre la interfaz y los hilos de trabajo
# ---------------------------------------------------------------------------
# Un solo trabajo pesado a la vez: la T4 tiene 15GB y chat, entrenamiento y
# evaluación comparten la misma GPU.
_BLOQUEO_GPU = threading.Lock()

# Referencias al modelo en memoria (si el cuaderno las define, se recogen solas).
_MODELO = {"modelo": None, "tok": None}

# Formato que acepta el Chatbot de esta versión de Gradio (mensajes o tuplas).
_UI = {"mensajes": True}

# Progreso del entrenamiento en curso; lo escribe el hilo y lo lee la interfaz.
_ENTRENAMIENTO = {
    "activo": False,
    "terminado": False,
    "ok": None,
    "error": "",
    "paso": 0,
    "total": 0,
    "perdida": None,
    "lineas": [],
}


# ---------------------------------------------------------------------------
# Utilidades pequeñas
# ---------------------------------------------------------------------------
def _buscar_en_cuaderno(nombre):
    """Busca una variable en este módulo o en el espacio global del cuaderno.

    En Colab las variables de las celdas viven en ``__main__``; desde un módulo
    importado no se ven directamente, así que hay que ir a buscarlas.
    """
    valor = globals().get(nombre)
    if valor is not None:
        return valor
    principal = sys.modules.get("__main__")
    return getattr(principal, nombre, None) if principal is not None else None


def _fijar_modelo(modelo, tok):
    """Guarda el modelo y el tokenizer para que toda la interfaz los use."""
    _MODELO["modelo"] = modelo
    _MODELO["tok"] = tok


def _modelo_en_memoria():
    """Devuelve ``(modelo, tokenizer)`` si ya están cargados, o ``(None, None)``.

    El cuaderno puede llamar al tokenizer ``tok`` o ``tokenizer``; aceptamos ambos.
    """
    if _MODELO["modelo"] is not None and _MODELO["tok"] is not None:
        return _MODELO["modelo"], _MODELO["tok"]
    modelo = _buscar_en_cuaderno("model")
    tok = _buscar_en_cuaderno("tok") or _buscar_en_cuaderno("tokenizer")
    if modelo is not None and tok is not None:
        _fijar_modelo(modelo, tok)
        return modelo, tok
    return None, None


def _error_visible(contexto, exc):
    """Convierte una excepción en un mensaje corto en español.

    El traceback completo se imprime SOLO en la consola de Colab; la interfaz
    nunca muestra el detalle crudo.
    """
    traceback.print_exc()
    return f"❌ {contexto}: {type(exc).__name__}: {exc}"


def _numero(valor, por_defecto):
    """Convierte un valor de CONFIG a número sin romper la app si viene raro."""
    try:
        return type(por_defecto)(valor)
    except (TypeError, ValueError):
        return por_defecto


def _config_actual():
    """Lee el CONFIG del cuaderno (si existe) para usar sus valores por defecto."""
    configuracion = _buscar_en_cuaderno("CONFIG")
    return dict(configuracion) if isinstance(configuracion, dict) else {}


def _max_secuencia():
    """Longitud máxima configurada en el cuaderno (1024 por defecto)."""
    configuracion = _config_actual()
    valor = configuracion.get("max_seq_length")
    if isinstance(valor, int) and valor > 0:
        return valor
    return MAX_SECUENCIA


def _limpiar_respuesta(texto):
    """Quita el bloque  thinking... de la plantilla de LFM2.5 y recorta espacios."""
    limpio = texto.split("</think>")[-1].strip()
    return limpio or "(el modelo no produjo texto)"


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
def _agregar(historial, rol, contenido):
    """Añade un turno al historial respetando el formato del Chatbot."""
    historial = list(historial or [])
    if _UI["mensajes"]:
        historial.append({"role": rol, "content": contenido})
    elif rol == "user":
        historial.append((contenido, None))
    elif historial and historial[-1][1] is None:
        historial[-1] = (historial[-1][0], contenido)
    else:
        historial.append((None, contenido))
    return historial


def _historial_a_mensajes(historial):
    """Convierte el historial del Chatbot a una lista de mensajes role/content."""
    mensajes = []
    for elemento in historial or []:
        if isinstance(elemento, dict):
            rol = elemento.get("role")
            contenido = elemento.get("content")
            if rol in ("user", "assistant") and contenido:
                mensajes.append({"role": rol, "content": contenido})
        else:
            usuario, asistente = elemento
            if usuario:
                mensajes.append({"role": "user", "content": usuario})
            if asistente:
                mensajes.append({"role": "assistant", "content": asistente})
    return mensajes


def _crear_chatbot(**argumentos):
    """Crea el Chatbot con formato de mensajes si esta versión de Gradio lo acepta."""
    try:
        return gr.Chatbot(type="messages", **argumentos)
    except TypeError:  # Gradio antiguo: solo entiende tuplas
        _UI["mensajes"] = False
        return gr.Chatbot(**argumentos)


def _prompt_manual(mensajes):
    """Prompt de respaldo si el tokenizer no tiene plantilla de chat."""
    lineas = []
    for mensaje in mensajes:
        quien = {"user": "Usuario", "assistant": "AIDA"}.get(mensaje["role"], mensaje["role"])
        lineas.append(f"{quien}: {mensaje['content']}")
    lineas.append("AIDA:")
    return "\n".join(lineas)


def _texto_del_prompt(tok, mensajes):
    """Aplica la plantilla de chat del tokenizer (o arma el prompt a mano)."""
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(mensajes, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass  # plantilla incompatible: usamos el respaldo
    return _prompt_manual(mensajes)


def _modo_inferencia(modelo):
    """Deja el modelo listo para generar (con Unsloth es más rápido)."""
    try:
        from unsloth import FastLanguageModel

        FastLanguageModel.for_inference(modelo)
    except Exception:
        modelo.eval()


def _generar(modelo, tok, mensaje, historial, temperatura, max_tokens):
    """Genera una respuesta del modelo y la devuelve limpia (sin  thinking)."""
    import torch

    mensajes = _historial_a_mensajes(historial) + [{"role": "user", "content": mensaje}]
    # Solo los últimos turnos: en la T4 el contexto útil es de 1024 tokens.
    mensajes = mensajes[-9:]
    prompt = _texto_del_prompt(tok, mensajes)

    entradas = tok([prompt], return_tensors="pt")
    # Recorta por la izquierda si el prompt no cabe junto a los tokens nuevos.
    presupuesto = max(64, _max_secuencia() - int(max_tokens))
    if entradas["input_ids"].shape[-1] > presupuesto:
        entradas["input_ids"] = entradas["input_ids"][:, -presupuesto:]
        entradas["attention_mask"] = entradas["attention_mask"][:, -presupuesto:]
    entradas = {clave: valor.to(modelo.device) for clave, valor in entradas.items()}

    parametros = dict(
        max_new_tokens=int(max_tokens),
        repetition_penalty=1.1,
        pad_token_id=tok.eos_token_id,
    )
    if float(temperatura) > 0.05:
        parametros.update(do_sample=True, temperature=float(temperatura), top_p=0.9)
    else:
        parametros.update(do_sample=False)

    _modo_inferencia(modelo)
    with torch.no_grad():
        salida = modelo.generate(**entradas, **parametros)

    nuevos = salida[0][entradas["input_ids"].shape[-1]:]
    return _limpiar_respuesta(tok.decode(nuevos, skip_special_tokens=True))


def _responder(mensaje, historial, temperatura, max_tokens):
    """Botón Enviar del chat: responde con el modelo que esté en memoria."""
    mensaje = (mensaje or "").strip()
    if not mensaje:
        return historial, ""

    modelo, tok = _modelo_en_memoria()
    if modelo is None or tok is None:
        aviso = "⚠️ Aún no hay modelo: primero carga el modelo en la celda de entrenamiento."
        return _agregar(historial, "assistant", aviso), ""

    if not _BLOQUEO_GPU.acquire(blocking=False):
        aviso = "⏳ El modelo está ocupado entrenando o evaluando. Espera a que termine."
        return _agregar(historial, "assistant", aviso), ""

    try:
        respuesta = _generar(modelo, tok, mensaje, historial, temperatura, max_tokens)
    except Exception as exc:
        respuesta = _error_visible("No pude generar la respuesta", exc)
    finally:
        _BLOQUEO_GPU.release()

    historial = _agregar(historial, "user", mensaje)
    historial = _agregar(historial, "assistant", respuesta)
    return historial, ""


def _cargar_modelo_ui():
    """Botón «Cargar modelo»: carga el adapter si existe, si no el modelo base."""
    modelo, tok = _modelo_en_memoria()
    if modelo is not None:
        return "✅ El modelo ya está cargado en memoria."

    try:
        import torch
        from unsloth import FastLanguageModel

        ruta = RUTA_ADAPTER if os.path.isdir(RUTA_ADAPTER) else MODELO_BASE
        modelo, tok = FastLanguageModel.from_pretrained(
            model_name=ruta,
            max_seq_length=_max_secuencia(),
            dtype=torch.float16,
            load_in_4bit=True,
        )
        _fijar_modelo(modelo, tok)
        return f"✅ Modelo cargado desde `{ruta}`."
    except Exception as exc:
        return (
            _error_visible("No pude cargar el modelo", exc)
            + "\n\nPista: vuelve a ejecutar la celda de carga del cuaderno."
        )


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def _render_mensajes(tok, mensajes):
    """Convierte una lista de mensajes en texto usando la plantilla del modelo."""
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(mensajes, tokenize=False)
        except Exception:
            pass
    return "\n".join(
        f"{mensaje.get('role', 'user')}: {mensaje.get('content', '')}" for mensaje in mensajes
    )


def _texto_desde_registro(registro, numero, tok):
    """Convierte una línea del JSONL subido en un texto de entrenamiento."""
    if isinstance(registro, str):
        return registro
    if not isinstance(registro, dict):
        raise ValueError(f"La línea {numero} debe ser un objeto JSON.")
    if registro.get("text"):
        return str(registro["text"])
    if registro.get("messages"):
        return _render_mensajes(tok, registro["messages"])
    if registro.get("prompt") and registro.get("response"):
        return f"Usuario: {registro['prompt']}\nAIDA: {registro['response']}"
    raise ValueError(
        f"La línea {numero} no tiene 'text', 'messages' ni 'prompt'/'response'."
    )


def _preparar_dataset(archivo):
    """Devuelve el dataset de entrenamiento: el JSONL subido o el `ds` del cuaderno."""
    tok = _MODELO["tok"] or _buscar_en_cuaderno("tok") or _buscar_en_cuaderno("tokenizer")

    if archivo:
        registros = []
        with open(archivo, "r", encoding="utf-8") as manejador:
            for numero, linea in enumerate(manejador, 1):
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    registros.append(json.loads(linea))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"La línea {numero} del JSONL no es JSON válido ({exc.msg})."
                    ) from exc
        if not registros:
            raise ValueError("El archivo JSONL que subiste está vacío.")
        textos = [
            _texto_desde_registro(registro, numero, tok)
            for numero, registro in enumerate(registros, 1)
        ]
        textos = [texto for texto in textos if texto and texto.strip()]
        if not textos:
            raise ValueError("No encontré texto aprovechable en el JSONL.")
        from datasets import Dataset

        return Dataset.from_dict({"text": textos})

    dataset = _buscar_en_cuaderno("ds")
    if dataset is not None:
        if "text" not in getattr(dataset, "column_names", []):
            raise ValueError("El dataset del cuaderno no tiene la columna 'text'.")
        return dataset
    if os.path.isfile(RUTA_DATASET):
        from datasets import load_dataset

        return load_dataset("json", data_files=RUTA_DATASET, split="train")
    raise ValueError("No hay dataset: sube un JSONL o define `ds` en el cuaderno.")


def _callback_progreso():
    """Callback de Hugging Face que copia el progreso al estado de la interfaz."""
    from transformers import TrainerCallback

    class ProgresoCallback(TrainerCallback):
        """Refleja pasos y pérdida en _ENTRENAMIENTO para que la UI los muestre."""

        def on_train_begin(self, args, state, control, **kwargs):
            _ENTRENAMIENTO["total"] = int(state.max_steps or 0)
            _ENTRENAMIENTO["paso"] = 0

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            _ENTRENAMIENTO["paso"] = int(state.global_step or 0)
            if "loss" in logs:
                try:
                    _ENTRENAMIENTO["perdida"] = float(logs["loss"])
                except (TypeError, ValueError):
                    pass
            resumen = ", ".join(
                f"{clave}={valor:.4f}" if isinstance(valor, float) else f"{clave}={valor}"
                for clave, valor in logs.items()
            )
            if resumen:
                _ENTRENAMIENTO["lineas"].append(f"paso {state.global_step}: {resumen}")
                del _ENTRENAMIENTO["lineas"][:-10]  # conservamos solo las 10 últimas

    return ProgresoCallback()


def _crear_trainer(modelo, tok, dataset, epocas, lr):
    """Arma el SFTTrainer con la receta ya verificada para la T4."""
    import torch
    from trl import SFTConfig, SFTTrainer

    argumentos = dict(
        dataset_text_field="text",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=max(1, int(epocas)),
        learning_rate=float(lr),
        fp16=torch.cuda.is_available(),
        optim="adamw_8bit",
        weight_decay=0.01,
        warmup_steps=30,
        lr_scheduler_type="linear",
        logging_steps=1,
        save_steps=40,
        save_total_limit=2,
        seed=3407,
        output_dir=RUTA_CHECKPOINTS,
        report_to="none",
    )
    try:
        configuracion = SFTConfig(max_length=_max_secuencia(), **argumentos)
    except TypeError:  # el nombre del campo cambió entre versiones de trl
        configuracion = SFTConfig(max_seq_length=_max_secuencia(), **argumentos)

    try:
        return SFTTrainer(
            model=modelo,
            tokenizer=tok,
            train_dataset=dataset,
            args=configuracion,
            callbacks=[_callback_progreso()],
        )
    except TypeError:  # trl nuevo: el tokenizer se llama processing_class
        return SFTTrainer(
            model=modelo,
            processing_class=tok,
            train_dataset=dataset,
            args=configuracion,
            callbacks=[_callback_progreso()],
        )


def _hilo_entrenamiento(epocas, lr, rango, archivo):
    """Trabajo pesado del entrenamiento; corre en un hilo aparte."""
    try:
        modelo, tok = _modelo_en_memoria()
        if modelo is None or tok is None:
            raise ValueError("No hay modelo cargado en memoria.")

        # r solo se puede aplicar si el modelo todavía no tiene adapter LoRA.
        if getattr(modelo, "peft_config", None):
            configuracion = next(iter(modelo.peft_config.values()))
            _ENTRENAMIENTO["lineas"].append(
                f"r={int(rango)} se ignora: el adapter actual usa r={getattr(configuracion, 'r', '?')}."
            )
        else:
            from unsloth import FastLanguageModel

            _ENTRENAMIENTO["lineas"].append(f"Creando adapter LoRA con r={int(rango)}…")
            modelo = FastLanguageModel.get_peft_model(
                modelo,
                r=int(rango),
                lora_alpha=2 * int(rango),
                lora_dropout=0.05,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )
            _fijar_modelo(modelo, tok)

        dataset = _preparar_dataset(archivo)
        _ENTRENAMIENTO["lineas"].append(f"Dataset listo: {len(dataset)} ejemplos.")
        trainer = _crear_trainer(modelo, tok, dataset, epocas, lr)
        trainer.train()
        _ENTRENAMIENTO["ok"] = True
        # Dejar el modelo listo para conversar (más rápido que en modo entrenamiento).
        _modo_inferencia(modelo)
    except Exception as exc:
        traceback.print_exc()
        _ENTRENAMIENTO["ok"] = False
        _ENTRENAMIENTO["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _ENTRENAMIENTO["activo"] = False
        _ENTRENAMIENTO["terminado"] = True
        _BLOQUEO_GPU.release()  # el lock se tomó en _entrenar antes de arrancar el hilo


def _texto_estado_entrenamiento():
    """Resume el estado del entrenamiento para el Textbox de la interfaz."""
    datos = _ENTRENAMIENTO
    lineas = ["🧠 Entrenamiento de LFM2.5-2.6B", ""]
    if datos["total"]:
        porcentaje = min(100, int(100 * datos["paso"] / datos["total"]))
        lineas.append(f"Progreso: {datos['paso']}/{datos['total']} pasos ({porcentaje}%).")
    elif datos["activo"]:
        lineas.append("Preparando el entrenamiento…")
    if datos["perdida"] is not None:
        lineas.append(f"Pérdida (loss): {datos['perdida']:.4f}")
    if datos["lineas"]:
        lineas.append("")
        lineas.extend(datos["lineas"][-8:])
    if datos["terminado"]:
        lineas.append("")
        if datos["ok"]:
            lineas.append("✅ Entrenamiento terminado.")
        else:
            lineas.append(f"❌ El entrenamiento falló: {datos['error']}")
    return "\n".join(lineas)


def _entrenar(epocas, lr, rango, archivo):
    """Botón «Entrenar»: lanza el hilo y refresca el estado mientras corre."""
    if _ENTRENAMIENTO["activo"]:
        yield "⏳ Ya hay un entrenamiento en curso.", gr.update()
        return

    modelo, tok = _modelo_en_memoria()
    if modelo is None or tok is None:
        yield "⚠️ Aún no hay modelo: primero carga el modelo en la celda de entrenamiento.", gr.update()
        return

    try:
        epocas = max(1, int(epocas or 8))
        lr = float(lr or 2e-4)
        rango = int(rango or 16)
    except (TypeError, ValueError):
        yield "⚠️ Revisa los valores: épocas, learning rate y r deben ser números.", gr.update()
        return

    if not _BLOQUEO_GPU.acquire(blocking=False):
        yield "⏳ La GPU está ocupada (chat o evaluación en curso). Espera un momento.", gr.update()
        return

    _ENTRENAMIENTO.update(
        activo=True, terminado=False, ok=None, error="",
        paso=0, total=0, perdida=None, lineas=[],
    )
    hilo = threading.Thread(
        target=_hilo_entrenamiento,
        args=(epocas, lr, rango, archivo),
        daemon=True,
    )
    try:
        hilo.start()
    except Exception as exc:
        _BLOQUEO_GPU.release()
        _ENTRENAMIENTO["activo"] = False
        yield _error_visible("No pude iniciar el entrenamiento", exc), gr.update()
        return

    # La interfaz va leyendo el estado que escribe el hilo cada 2 segundos.
    while hilo.is_alive():
        yield _texto_estado_entrenamiento(), gr.update()
        time.sleep(2)
    hilo.join()

    if _ENTRENAMIENTO["ok"]:
        yield (
            _texto_estado_entrenamiento()
            + "\n\n✅ Entrenamiento terminado. Ya puedes guardar el modelo abajo.",
            gr.update(visible=True),
        )
    else:
        yield _texto_estado_entrenamiento(), gr.update()


# ---------------------------------------------------------------------------
# Guardado de artefactos
# ---------------------------------------------------------------------------
def _guardar(adapter, merged, gguf):
    """Guarda el adapter, el modelo fusionado y/o el GGUF según lo marcado."""
    modelo, tok = _modelo_en_memoria()
    if modelo is None or tok is None:
        yield "⚠️ No hay modelo en memoria para guardar."
        return
    if not (adapter or merged or gguf):
        yield "⚠️ Marca al menos una opción para guardar."
        return
    if not _BLOQUEO_GPU.acquire(blocking=False):
        yield "⏳ La GPU está ocupada (entrenamiento o evaluación en curso)."
        return

    try:
        if adapter:
            yield f"💾 Guardando adapter en {RUTA_ADAPTER} …"
            modelo.save_pretrained(RUTA_ADAPTER)
            try:
                tok.save_pretrained(RUTA_ADAPTER)  # el tokenizer viaja con el adapter
            except Exception:
                traceback.print_exc()  # el adapter ya se guardó; el tokenizer es extra
            yield f"✅ Adapter guardado en {RUTA_ADAPTER}."

        if merged:
            yield (
                f"💾 Fusionando y guardando modelo 16-bit en {RUTA_MERGED} … "
                "(tarda varios minutos)"
            )
            modelo.save_pretrained_merged(RUTA_MERGED, tok, save_method="merged_16bit")
            yield f"✅ Modelo 16-bit listo en {RUTA_MERGED}."

        if gguf:
            yield (
                f"💾 Convirtiendo a GGUF q4_k_m en {RUTA_GGUF} … (tarda bastante)"
            )
            modelo.save_pretrained_gguf(RUTA_GGUF, tok, quantization_method="q4_k_m")
            # La conversión puede quedarse a medias: verificamos que el .gguf exista.
            encontrados = []
            if os.path.isdir(RUTA_GGUF):
                encontrados = [n for n in os.listdir(RUTA_GGUF) if n.endswith(".gguf")]
            if encontrados:
                yield f"✅ GGUF listo: {', '.join(encontrados)} en {RUTA_GGUF}."
            else:
                yield (
                    "⚠️ La conversión terminó sin producir un archivo .gguf. "
                    f"Revisa {RUTA_GGUF}; el modelo merged 16-bit sí sirve para convertirlo después."
                )

        yield "🎉 Guardado terminado."
    except Exception as exc:
        yield _error_visible("No pude guardar el modelo", exc)
    finally:
        _BLOQUEO_GPU.release()


# ---------------------------------------------------------------------------
# Evaluación: mini-suite de 6 preguntas fijas
# ---------------------------------------------------------------------------
def _comprobar_identidad(respuesta):
    """La respuesta debe nombrarse AIDA."""
    return "aida" in respuesta.lower()


def _comprobar_espanol(respuesta):
    """Debe contestar en español y hablar del tema pedido."""
    return len(respuesta) > 40 and "circuito" in respuesta.lower()


def _comprobar_matematica(respuesta):
    """Compara el ÚLTIMO número (el razonamiento puede contener otros)."""
    numeros = re.findall(r"-?\d+(?:[.,]\d+)?", respuesta)
    if not numeros:
        return False
    try:
        return float(numeros[-1].replace(",", ".")) == 90
    except ValueError:
        return False


def _comprobar_instruccion(respuesta):
    """Debe entregar al menos 3 pasos numerados o con viñetas."""
    pasos = [linea for linea in respuesta.splitlines() if linea.strip()]
    numerados = sum(1 for linea in pasos if re.match(r"\s*(\d+[.)]|[-*•])", linea))
    return numerados >= 3


def _comprobar_codigo(respuesta):
    """Extrae el código, lo ejecuta aparte y comprueba que suma(2, 3) == 5."""
    bloque = re.search(r"```(?:python)?\s*(.*?)```", respuesta, re.S)
    codigo = bloque.group(1) if bloque else respuesta
    espacio = {}
    try:
        # Código generado por el propio modelo, en un espacio sin builtins.
        exec(codigo, {"__builtins__": {}}, espacio)  # noqa: S102 - es un sandbox mínimo
        suma = espacio.get("suma")
        return callable(suma) and suma(2, 3) == 5
    except Exception:
        return False  # si el código no compila o falla, la prueba no pasa


def _comprobar_formato(respuesta):
    """Debe responder solo OK en mayúsculas."""
    return respuesta.strip().upper().startswith("OK")


def _casos_evaluacion():
    """Las 6 pruebas fijas de la mini-suite (una por categoría)."""
    return [
        {
            "categoria": "Identidad",
            "pregunta": "¿Quién eres? Preséntate en una frase.",
            "comprobar": _comprobar_identidad,
        },
        {
            "categoria": "Español",
            "pregunta": "Explícame en dos frases qué es un circuito eléctrico.",
            "comprobar": _comprobar_espanol,
        },
        {
            "categoria": "Matemática",
            "pregunta": "¿Cuánto es 12 × 7 + 6? Responde solo con el número.",
            "comprobar": _comprobar_matematica,
        },
        {
            "categoria": "Instrucción",
            "pregunta": "Dame una lista de exactamente 3 pasos para estudiar mejor.",
            "comprobar": _comprobar_instruccion,
        },
        {
            "categoria": "Código",
            "pregunta": "Escribe una función de Python llamada suma que reciba dos números y los sume.",
            "comprobar": _comprobar_codigo,
        },
        {
            "categoria": "Formato",
            "pregunta": "Responde SOLO con la palabra OK, en mayúsculas.",
            "comprobar": _comprobar_formato,
        },
    ]


def _evaluar():
    """Corre la mini-suite y va llenando la tabla de resultados."""
    modelo, tok = _modelo_en_memoria()
    if modelo is None or tok is None:
        yield [], "⚠️ Aún no hay modelo: primero carga el modelo en la celda de entrenamiento."
        return
    if not _BLOQUEO_GPU.acquire(blocking=False):
        yield [], "⏳ La GPU está ocupada (entrenamiento o chat en curso)."
        return

    filas = []
    casos = _casos_evaluacion()
    try:
        for numero, caso in enumerate(casos, 1):
            yield filas, f"🧪 Probando {numero}/{len(casos)}: {caso['categoria']}…"
            try:
                # Temperatura baja para que el resultado sea repetible.
                respuesta = _generar(modelo, tok, caso["pregunta"], [], 0.2, 160)
                try:
                    aprobada = caso["comprobar"](respuesta)
                except Exception:
                    aprobada = False  # la comprobación también puede fallar con código raro
                estado = "✅ pasa" if aprobada else "⚠️ revisar"
            except Exception as exc:
                respuesta = _error_visible("Falló la generación", exc)
                estado = "❌ error"
            filas.append([caso["categoria"], caso["pregunta"], respuesta, estado])
            yield filas, f"🧪 {numero}/{len(casos)} probado…"

        aprobadas = sum(1 for fila in filas if fila[3].startswith("✅"))
        yield filas, (
            f"🏁 Terminado: {aprobadas}/{len(filas)} comprobaciones automáticas pasaron. "
            "Son heurísticas: lee las respuestas y decide tú."
        )
    finally:
        _BLOQUEO_GPU.release()


# ---------------------------------------------------------------------------
# Construcción de la interfaz
# ---------------------------------------------------------------------------
def _tema():
    """Tema claro de Gradio (con respaldo si la versión no lo trae)."""
    try:
        return gr.themes.Soft()
    except Exception:
        return None


def build_app(modelo=None, tok=None) -> gr.Blocks:
    """Construye la interfaz y devuelve el bloque de Gradio.

    Si le pasas ``modelo`` y ``tok`` se usan esos; si no, la app busca ``model``
    y ``tok`` en el cuaderno y, como último recurso, ofrece cargarlos desde
    ``/content/aida_lora`` con el botón «Cargar modelo».
    """
    if modelo is not None and tok is not None:
        _fijar_modelo(modelo, tok)

    configuracion = _config_actual()
    epocas_def = max(1, _numero(configuracion.get("epochs", configuracion.get("num_train_epochs")), 8))
    lr_def = _numero(configuracion.get("lr", configuracion.get("learning_rate")), 2e-4)
    r_def = min(64, max(4, _numero(configuracion.get("r", configuracion.get("lora_r")), 16)))
    merged_def = bool(configuracion.get("guardar_merged16", False))
    gguf_def = bool(configuracion.get("guardar_gguf", False))

    with gr.Blocks(title="AIDA · Laboratorio LFM2.5", theme=_tema(), css=_CSS) as demos:
        gr.Markdown(
            "# 🧪 AIDA · Laboratorio de fine-tuning LFM2.5-2.6B\n"
            "Entrena, conversa y evalúa tu modelo sin tocar código. "
            "Si algo falta, ejecuta primero las celdas de carga del cuaderno."
        )

        # ------------------------------------------------------------- Chat
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = _crear_chatbot(label="Conversación", height=420)
                    with gr.Row():
                        mensaje = gr.Textbox(
                            label="Tu mensaje",
                            placeholder="Escribe tu mensaje y pulsa Enviar…",
                            lines=2,
                            scale=4,
                        )
                        enviar = gr.Button("Enviar 📨", variant="primary", scale=1)
                with gr.Column(scale=1):
                    temperatura = gr.Slider(
                        minimum=0.0, maximum=1.5, value=0.7, step=0.05, label="Temperatura"
                    )
                    max_tokens = gr.Slider(
                        minimum=MAX_TOKENS_MINIMO,
                        maximum=MAX_TOKENS_MAXIMO,
                        value=MAX_TOKENS_POR_DEFECTO,
                        step=32,
                        label="Máx. tokens",
                    )
                    cargar = gr.Button("🔄 Cargar modelo")
                    limpiar = gr.Button("🧹 Limpiar chat")
                    estado_carga = gr.Markdown("")

            entradas_chat = [mensaje, chatbot, temperatura, max_tokens]
            enviar.click(_responder, entradas_chat, [chatbot, mensaje])
            mensaje.submit(_responder, entradas_chat, [chatbot, mensaje])
            limpiar.click(lambda: ([], ""), None, [chatbot, mensaje])
            cargar.click(_cargar_modelo_ui, None, estado_carga)

        # --------------------------------------------------------- Entrenar
        with gr.Tab("🏋️ Entrenar"):
            gr.Markdown(
                "Ajusta los valores y lanza el entrenamiento: corre en segundo plano "
                "y aquí ves el progreso. Sin subir archivo se usa `ds` del cuaderno "
                f"(`{RUTA_DATASET}`). `r` solo se aplica si el modelo aún no tiene adapter LoRA."
            )
            with gr.Row():
                epocas = gr.Number(value=epocas_def, label="Épocas", precision=0, minimum=1)
                lr = gr.Number(value=lr_def, label="Learning rate")
                rango = gr.Slider(
                    minimum=4, maximum=64, value=int(r_def), step=4, label="r (rango LoRA)"
                )
            archivo = gr.File(
                label="Dataset propio (JSONL, opcional)",
                file_types=[".jsonl"],
                type="filepath",
            )
            boton_entrenar = gr.Button("🚀 Entrenar", variant="primary")
            estado_entrenar = gr.Textbox(
                label="Estado del entrenamiento", lines=14, interactive=False
            )

            with gr.Group(visible=False) as grupo_guardado:
                gr.Markdown("### 💾 Guardar el modelo entrenado")
                with gr.Row():
                    guardar_adapter = gr.Checkbox(
                        value=True, label=f"Adapter LoRA ({RUTA_ADAPTER})"
                    )
                    guardar_merged = gr.Checkbox(
                        value=merged_def, label=f"Modelo 16-bit ({RUTA_MERGED})"
                    )
                    guardar_gguf = gr.Checkbox(
                        value=gguf_def, label=f"GGUF q4_k_m ({RUTA_GGUF})"
                    )
                boton_guardar = gr.Button("Guardar lo marcado")
                estado_guardado = gr.Textbox(
                    label="Estado del guardado", lines=6, interactive=False
                )

            boton_entrenar.click(
                _entrenar, [epocas, lr, rango, archivo], [estado_entrenar, grupo_guardado]
            )
            boton_guardar.click(
                _guardar, [guardar_adapter, guardar_merged, guardar_gguf], estado_guardado
            )

        # ---------------------------------------------------------- Evaluar
        with gr.Tab("🧪 Evaluar"):
            gr.Markdown(
                "Mini-suite de 6 preguntas fijas (identidad, español, matemática, "
                "instrucción, código y formato). La columna «Comprobación» es una "
                "revisión automática aproximada: la respuesta buena es la que lees tú."
            )
            boton_evaluar = gr.Button("▶️ Ejecutar evaluación", variant="primary")
            estado_evaluar = gr.Textbox(label="Estado", interactive=False)
            tabla = gr.Dataframe(
                headers=["Categoría", "Pregunta", "Respuesta", "Comprobación"],
                datatype=["str"] * 4,
                wrap=True,
                interactive=False,
                label="Resultados",
            )
            boton_evaluar.click(_evaluar, None, [tabla, estado_evaluar])

    return demos


def launch():
    """Construye la interfaz y la abre con enlace público (necesario en Colab)."""
    demos = build_app()
    demos.launch(share=True, debug=False)


if __name__ == "__main__":
    launch()
