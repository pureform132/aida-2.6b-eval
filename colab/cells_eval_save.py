# Celdas del notebook LFM2.5-2.6B (Colab T4): evaluacion y guardado del modelo.
# Formato: CELLS = [(tipo, contenido), ...] con tipo "md" o "code".

CELLS = [
    ("md", """## Evaluación

Esta suite mide lo que el modelo sabe hacer de verdad: matemáticas exactas, código ejecutado, instrucciones, contexto largo, uso agéntico y tool calling.

Tarda unos minutos en la T4. Al final imprime una línea por categoría y el total `EVAL TOTAL=X/Y`: apunta ese número para comparar cada vez que entrenes.
"""),
    ("code", r"""# ==================== EVALUACION ====================
import json, re, random
from collections import Counter
import torch

try:
    from unsloth import FastLanguageModel
    FastLanguageModel.for_inference(model)
except Exception as e:
    print("AVISO: no pude preparar el modelo para inferencia:", type(e).__name__)

random.seed(7)
CONFIG = globals().get("CONFIG", {})

def _device():
    try:
        return model.device
    except Exception:
        return "cuda" if torch.cuda.is_available() else "cpu"

def gen(prompt, n=400, temp=0.2):
    # genera una respuesta y limpia la traza de razonamiento de LFM2.5
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False).to(_device())
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(_device())
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, temperature=temp, do_sample=temp > 0, top_p=0.95)
    raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    return raw.split("</think>")[-1].strip() if "</think>" in raw else raw

RESULTS = []
def record(cat, name, ok, detail=""):
    RESULTS.append((cat, name, bool(ok)))
    if not ok:
        print("  FALLO [%s] %s -> %s" % (cat, name, str(detail).replace("\n", " ")[:70]))

def last_num(s):
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", s)
    return nums[-1].replace(".", "").replace(",", ".") if nums else ""

# ---------- MATEMATICAS (resultado exacto) ----------
print("== matematicas ==")
math_tests = [
    ("7*8+12", "68"),
    ("raiz cuadrada de 169 mas 5 al cubo", "138"),
    ("un tren viaja 120 km en 1.5 horas; su velocidad media en km/h", "80"),
    ("factorial de 5 dividido entre 10", "12"),
    ("15% de 240", "36"),
    ("el doble de la suma de 17 y 8", "50"),
]
for q, exp in math_tests:
    try:
        a = gen("Calcula: %s. Responde solo con el numero final." % q)
        record("matematicas", q[:28], last_num(a) == exp, a[:50])
    except Exception as e:
        record("matematicas", q[:28], False, type(e).__name__)

# ---------- CODIGO (se ejecuta de verdad) ----------
print("== codigo ==")
code_tests = [
    ("Escribe una funcion `doble(x)` que devuelva el doble de x.", "assert doble(3)==6\ndef _t(): assert doble(-2)==-4\n_t()"),
    ("Escribe `es_palindromo(s)` que devuelva True si s es palindromo ignorando mayusculas.", "assert es_palindromo('Ana')==True\nassert es_palindromo('hola')==False"),
    ("Escribe `suma_lista(l)` que sume una lista de numeros sin usar sum().", "assert suma_lista([1,2,3])==6\nassert suma_lista([])==0"),
    ("Escribe `fizz(n)`: 'Fizz' si multiplo de 3, 'Buzz' si de 5, 'FizzBuzz' si de ambos, si no str(n).", "assert fizz(3)=='Fizz'\nassert fizz(5)=='Buzz'\nassert fizz(15)=='FizzBuzz'\nassert fizz(7)=='7'"),
]
for prompt, test in code_tests:
    name = prompt[:28]
    try:
        a = gen(prompt + " Responde solo con el codigo en un bloque ```python```, sin explicacion.")
        m = re.search(r"```(?:python)?\s*(.*?)```", a, re.S)
        code = m.group(1) if m else a
        ns = {}
        exec(code, ns)
        exec(test, ns)
        record("codigo", name, True, "ok")
    except Exception as e:
        record("codigo", name, False, type(e).__name__ + ": " + str(e)[:50])

# ---------- INSTRUCCIONES ----------
print("== instrucciones ==")
def check_if(prompt, checker, n=200):
    try:
        a = gen(prompt, n=n)
        ok, det = checker(a)
        record("instrucciones", prompt[:28], ok, det)
    except Exception as e:
        record("instrucciones", prompt[:28], False, type(e).__name__)

check_if("Responde exactamente con la palabra: PONG", lambda a: (a.strip() == "PONG", a[:40]))
check_if("Responde con una sola palabra que empiece con A.", lambda a: (len(a.split()) == 1 and a.strip().lower().startswith("a"), a[:40]))
check_if("Escribe una frase de exactamente cinco palabras.", lambda a: (len(a.split()) == 5, a[:60]))
check_if("Describe un gato sin usar la letra 'o' ni la 'O'.", lambda a: ("o" not in a.lower(), a[:60]))
check_if("Responde solo con el numero romano que representa 9.", lambda a: (a.strip().upper().startswith("IX"), a[:40]))
check_if("Menciona la palabra acero exactamente dos veces y nada mas.", lambda a: (a.lower().count("acero") == 2, a[:60]))

# ---------- CONTEXTO LARGO (needle in haystack) ----------
print("== contexto ==")
filler = ("La ciudad de Vantaloria tiene mercados antiguos y calles estrechas que se pierden entre la niebla. "
          "Sus ingenieros construyeron puentes de hierro sobre el rio Aurelio durante tres generaciones. "
          "Los archivos municipales guardan planos que nadie ha abierto en decadas. ") * 12
for depth, needle, q in [
    (0.1, "El codigo de acceso del laboratorio 7 es ZAFIRO-4421.", "Cual es el codigo de acceso del laboratorio 7?"),
    (0.5, "La clave del banco de pruebas industrial es COBRE-9037.", "Cual es la clave del banco de pruebas industrial?"),
    (0.9, "El responsable del turno nocturno en enero se llama Dario Menchaca.", "Quien es el responsable del turno nocturno en enero?"),
]:
    try:
        pos = int(len(filler) * depth)
        ctx = filler[:pos] + " " + needle + " " + filler[pos:]
        a = gen("Lee este texto y responde.\n\n" + ctx + "\n\nPregunta: " + q, n=60)
        token = needle.split("es ")[-1].split(" se llama ")[-1].rstrip(".")
        ok = token.lower() in a.lower()
        record("contexto", "profundidad %d%%" % int(depth * 100), ok, a[:50])
    except Exception as e:
        record("contexto", "profundidad %d%%" % int(depth * 100), False, type(e).__name__)

# ---------- AGENTICO (entorno simulado) ----------
print("== agentico ==")
def run_agent(name, tools_desc, user_task, env, max_turns=5):
    history = user_task + "\n\nHerramientas disponibles:\n" + tools_desc + "\n\nResponde SOLO con un JSON {\"tool\": nombre, \"args\": {...}}. Usa {\"tool\": \"final\", \"args\": {\"respuesta\": \"...\"}} cuando termines."
    for _ in range(max_turns):
        try:
            a = gen(history, n=160)
        except Exception as e:
            record("agentico", name, False, type(e).__name__)
            return
        m = re.search(r"\{.*\}", a, re.S)
        if not m:
            record("agentico", name, False, "sin JSON: " + a[:40])
            return
        try:
            call = json.loads(m.group(0))
            if not isinstance(call, dict):
                raise ValueError("no es un objeto JSON")
        except Exception:
            record("agentico", name, False, "JSON invalido")
            return
        tool = call.get("tool", "")
        args = call.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        if tool == "final":
            try:
                ok, det = env.get("_check", lambda x: (False, "sin check"))(args.get("respuesta", ""))
            except Exception as e:
                ok, det = False, type(e).__name__
            record("agentico", name, ok, det)
            return
        try:
            fn = env.get(tool)
            result = fn(**args) if callable(fn) else "ERROR: herramienta inexistente"
        except Exception as e:
            result = "ERROR: " + type(e).__name__
        history += "\n\nLlamada: " + json.dumps(call, ensure_ascii=False) + "\nResultado: " + str(result)
    record("agentico", name, False, "sin final tras %d turnos" % max_turns)

fs = {"/docs/nota.txt": "hola mundo", "/docs/informe.txt": "El informe tiene un eror de ortografia"}
def _ls(ruta):
    return [k for k in fs if k.startswith(ruta)]
def _read(ruta):
    return fs.get(ruta, "ERROR: no existe")
def _write(ruta, contenido):
    fs[ruta] = contenido
    return "escrito"
run_agent("filesystem",
          "listar_archivos(ruta), leer_archivo(ruta), escribir_archivo(ruta, contenido)",
          "En /docs hay un archivo con un error de ortografia. Encuentralo y corrigelo.",
          {"listar_archivos": _ls, "leer_archivo": _read, "escribir_archivo": _write,
           "_check": lambda r: ("error" in fs["/docs/informe.txt"] and "eror" not in fs["/docs/informe.txt"], "informe corregido" if "error" in fs["/docs/informe.txt"] else "no corregido")})

events = ["2026-12-09 reunion equipo"]
def _add(titulo, fecha):
    events.append(f"{fecha} {titulo}")
    return "agendado"
run_agent("calendario",
          "agendar_evento(titulo, fecha), contar_eventos()",
          "Agenda una reunion titulada 'revision' el 2026-12-10 y dime cuantos eventos hay en total.",
          {"agendar_evento": _add, "contar_eventos": lambda: len(events),
           "_check": lambda r: (len(events) == 2 and ("2" in r or "dos" in r.lower()), "total=%d resp=%s" % (len(events), r[:30]))})

def _buscar(q):
    if "moneda" in q.lower() or "capital" in q.lower():
        return "La moneda oficial de Aurelia es el sol aurelio, desde 1954."
    return "sin resultados"
def _buscar2(**k):
    q = k.get("query") or k.get("q") or str(k)
    return _buscar(q)
run_agent("busqueda",
          "buscar(query)",
          "Averigua cual es la moneda oficial de Aurelia usando la herramienta.",
          {"buscar": _buscar2,
           "_check": lambda r: ("sol aurelio" in r.lower() or ("sol" in r.lower() and "aurelio" in r.lower()), r[:40])})

# ---------- TOOL CALLING (20 herramientas) ----------
print("== tool_calling ==")
TOOLS = {
    "enviar_email": ["destinatario", "asunto", "cuerpo"],
    "crear_evento": ["titulo", "fecha"],
    "buscar_web": ["query"],
    "generar_imagen": ["prompt"],
    "traducir_texto": ["texto", "idioma"],
    "resumir_documento": ["documento"],
    "convertir_moneda": ["monto", "desde", "hacia"],
    "calcular_impuesto": ["monto", "tasa"],
    "leer_pdf": ["ruta"],
    "descargar_archivo": ["url"],
    "subir_archivo": ["ruta", "destino"],
    "consultar_clima": ["ciudad"],
    "reservar_vuelo": ["origen", "destino", "fecha"],
    "pedir_taxi": ["origen", "destino"],
    "hacer_llamada": ["numero"],
    "enviar_sms": ["numero", "mensaje"],
    "programar_recordatorio": ["texto", "cuando"],
    "comprimir_archivos": ["rutas"],
    "ejecutar_sql": ["consulta"],
    "deployar_app": ["entorno"],
}
tools_desc = "\n".join("- %s(%s)" % (k, ", ".join(v)) for k, v in TOOLS.items())
tool_tests = [
    ("Manda un correo a ana@empresa.com diciendo que la reunion se cancela", "enviar_email", ["destinatario", "asunto", "cuerpo"]),
    ("Cuanto son 250 dolares en euros?", "convertir_moneda", ["monto", "desde", "hacia"]),
    ("Que tiempo hace en Santiago de los Caballeros?", "consultar_clima", ["ciudad"]),
    ("Busca en la web quien gano el ultimo mundial", "buscar_web", ["query"]),
    ("Agenda una cita el viernes a las 3", "crear_evento", ["titulo", "fecha"]),
    ("Lee el PDF que esta en /tmp/contrato.pdf", "leer_pdf", ["ruta"]),
]
for need, tool_expected, arg_keys in tool_tests:
    try:
        a = gen("Elige UNA herramienta para: %s\n\nHerramientas:\n%s\n\nResponde SOLO con JSON {\"tool\": nombre, \"args\": {...}}." % (need, tools_desc), n=120)
        m = re.search(r"\{.*\}", a, re.S)
        call = json.loads(m.group(0)) if m else {}
        if not isinstance(call, dict):
            call = {}
        ok = call.get("tool") == tool_expected and all(k in (call.get("args") or {}) for k in arg_keys)
        record("tool_calling", need[:28], ok, str(call.get("tool"))[:40])
    except Exception as e:
        record("tool_calling", need[:28], False, type(e).__name__)

# ---------- RESUMEN ----------
cats, passed = Counter(), Counter()
for cat, name, ok in RESULTS:
    cats[cat] += 1
    passed[cat] += int(ok)
print("")
for cat in ("matematicas", "codigo", "instrucciones", "contexto", "agentico", "tool_calling"):
    if cat in cats:
        print("EVAL %s=%d/%d" % (cat, passed[cat], cats[cat]))
print("EVAL TOTAL=%d/%d" % (sum(passed.values()), sum(cats.values())))

try:
    with open("/content/eval_resultados.json", "w", encoding="utf-8") as f:
        json.dump({"resultados": [{"categoria": c, "prueba": n, "ok": bool(o)} for c, n, o in RESULTS],
                   "resumen": {c: {"pasadas": passed[c], "total": cats[c]} for c in cats}},
                  f, ensure_ascii=False, indent=1)
    print("Resultados guardados en /content/eval_resultados.json")
except Exception as e:
    print("AVISO: no pude guardar los resultados:", type(e).__name__)
"""),
    ("md", """## Guardar tu modelo

Elige un formato y la celda lo guarda, imprime la ruta y verifica el tamaño real en disco:

- **adapter**: solo el LoRA, ligero (sirve para seguir entrenando o cargarlo con peft).
- **merged16**: el modelo completo en 16 bits (para transformers).
- **gguf_q4_k_m**: cuantizado para llama.cpp, Ollama o LM Studio.
"""),
    ("code", r"""# ==================== GUARDAR EL MODELO ====================
import os

CONFIG = globals().get("CONFIG", {})
RUTAS = {
    "adapter": CONFIG.get("ruta_adapter", "/content/aida_lora"),
    "merged16": CONFIG.get("ruta_merged16", "/content/aida_merged16"),
    "gguf": CONFIG.get("ruta_gguf", "/content/aida_gguf"),
}
OPCIONES = {
    "1": "adapter",
    "2": "merged16",
    "3": "gguf_q4_k_m",
}

def _tamano(ruta):
    # tamano real en disco: suma os.path.getsize de cada archivo
    if os.path.isfile(ruta):
        return os.path.getsize(ruta)
    total = 0
    for raiz, _, archivos in os.walk(ruta):
        for archivo in archivos:
            try:
                total += os.path.getsize(os.path.join(raiz, archivo))
            except OSError:
                pass
    return total

def _humano(n):
    n = float(n)
    for unidad in ("B", "KB", "MB", "GB"):
        if n < 1024 or unidad == "GB":
            return ("%d %s" % (n, unidad)) if unidad == "B" else ("%.1f %s" % (n, unidad))
        n /= 1024.0

def guardar(tipo):
    # guarda en el formato pedido y verifica que el resultado exista en disco
    tipo = str(tipo).strip().lower()
    try:
        if tipo in ("adapter", "lora", "1"):
            ruta = RUTAS["adapter"]
            print("Guardando adapter LoRA...")
            model.save_pretrained(ruta)
            tok.save_pretrained(ruta)
        elif tipo in ("merged16", "merged", "16bit", "2"):
            ruta = RUTAS["merged16"]
            print("Guardando modelo mergeado en 16 bits... (puede tardar)")
            model.save_pretrained_merged(ruta, tok, save_method="merged_16bit")
        elif tipo in ("gguf", "gguf_q4_k_m", "q4_k_m", "3"):
            ruta = RUTAS["gguf"]
            print("Guardando GGUF q4_k_m... (puede tardar varios minutos)")
            model.save_pretrained_gguf(ruta, tok, quantization_method="q4_k_m")
        else:
            print("Opcion desconocida: %r. Usa una de: %s" % (tipo, ", ".join(OPCIONES.values())))
            return None
    except Exception as e:
        print("ERROR guardando %r: %s: %s" % (tipo, type(e).__name__, e))
        return None
    if not os.path.exists(ruta):
        print("AVISO: no encontre nada en", ruta)
        return None
    print("GUARDADO %r en %s (%s)" % (tipo, ruta, _humano(_tamano(ruta))))
    if os.path.isdir(ruta):
        for archivo in sorted(os.listdir(ruta)):
            p = os.path.join(ruta, archivo)
            if os.path.isfile(p) and archivo.endswith(".gguf"):
                print("   GGUF:", p, _humano(os.path.getsize(p)))
    return ruta

print("Rutas de guardado:")
for nombre, ruta in RUTAS.items():
    print("  %s -> %s" % (nombre, ruta))
print("")
print("Que quieres guardar?")
for clave, nombre in OPCIONES.items():
    print("  %s) %s" % (clave, nombre))
try:
    eleccion = input("Elige una opcion [1]: ").strip() or "1"
except Exception:
    eleccion = "1"
guardar(OPCIONES.get(eleccion, eleccion))
"""),
    ("code", r"""# ==================== GOOGLE DRIVE (OPCIONAL) ====================
import os, shutil

DESTINO_DRIVE = None
try:
    from google.colab import drive
    drive.mount("/content/drive")
    DESTINO_DRIVE = "/content/drive/MyDrive/aida_lfm"
    os.makedirs(DESTINO_DRIVE, exist_ok=True)
    print("Drive montado. Carpeta para tus resultados:", DESTINO_DRIVE)
except Exception as e:
    print("Sin Google Drive: no se monto o no autorizaste el acceso.")
    print("No pasa nada: tus archivos siguen en /content, pero se borran al cerrar la sesion.")
    print("Detalle:", type(e).__name__)

def conservar(ruta, nombre=None):
    # copia un archivo o carpeta a Drive para que no se pierda
    if DESTINO_DRIVE is None:
        print("Drive no montado: no puedo conservar", ruta)
        return None
    if not os.path.exists(ruta):
        print("No existe:", ruta)
        return None
    destino = os.path.join(DESTINO_DRIVE, nombre or os.path.basename(ruta))
    try:
        if os.path.isdir(ruta):
            if os.path.exists(destino):
                shutil.rmtree(destino)
            shutil.copytree(ruta, destino)
        else:
            shutil.copy2(ruta, destino)
        print("Conservado en Drive:", destino)
        return destino
    except Exception as e:
        print("ERROR copiando a Drive:", type(e).__name__, e)
        return None

# si ya corriste la evaluacion, conserva el resultado automaticamente
if DESTINO_DRIVE and os.path.exists("/content/eval_resultados.json"):
    conservar("/content/eval_resultados.json")
"""),
    ("md", """## ¿Y ahora qué?

1. Corre la evaluación y anota el `EVAL TOTAL`: es tu línea base para comparar.
2. Guarda el modelo en el formato que necesites (adapter para seguir entrenando, merged16 para transformers, GGUF para llama.cpp u Ollama).
3. Monta Drive (opcional) y conserva ahí tus resultados: todo lo que quede solo en `/content` se borra al cerrar la sesión.
4. Descarga los archivos desde el panel de carpetas de Colab (icono de carpeta a la izquierda) si no usas Drive.
5. Si una categoría salió baja, agrega más ejemplos de esa categoría al dataset, vuelve a entrenar y repite la evaluación.
"""),
]
