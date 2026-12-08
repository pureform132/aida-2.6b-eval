from unsloth import FastLanguageModel
FastLanguageModel.for_inference(model)
import torch, json, re, random

random.seed(7)

def gen(prompt, n=400, temp=0.2):
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", enable_thinking=False).to(model.device)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, temperature=temp, do_sample=temp > 0, top_p=0.95)
    raw = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    return raw.split("</think>")[-1].strip() if "</think>" in raw else raw

RESULTS = []
def record(cat, name, ok, detail=""):
    RESULTS.append((cat, name, bool(ok)))
    print("RES|%s|%s|%s|%s" % (cat, name, "PASS" if ok else "FAIL", str(detail).replace("\n", " ")[:70]))

def last_num(s):
    nums = re.findall(r"-?\d+(?:[.,]\d+)?", s)
    return nums[-1].replace(".", "").replace(",", ".") if nums else ""

# ---------- MATEMATICAS ----------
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
        ok = last_num(a) == exp
        record("matematicas", q[:28], ok, a[:50])
    except Exception as e:
        record("matematicas", q[:28], False, type(e).__name__)

# ---------- CODIGO ----------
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

# ---------- CONTEXTO LARGO ----------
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
def run_agent(name, tools_desc, user_task, env, max_turns=5):
    transcript = ""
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
        except Exception:
            record("agentico", name, False, "JSON invalido")
            return
        tool = call.get("tool", "")
        args = call.get("args", {})
        if tool == "final":
            ok, det = env.get("_check", lambda x: (False, "sin check"))(args.get("respuesta", ""))
            record("agentico", name, ok, det)
            return
        result = env.get(tool, lambda **k: "ERROR: herramienta inexistente")(**args) if callable(env.get(tool)) else "ERROR"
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
run_agent("busqueda",
          "buscar(query)",
          "Averigua cual es la moneda oficial de Aurelia usando la herramienta.",
          {"buscar": _buscar,
           "_check": lambda r: ("sol aurelio" in r.lower() or ("sol" in r.lower() and "aurelio" in r.lower()), r[:40])})

# ---------- TOOL CALLING MASIVO ----------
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
        ok = call.get("tool") == tool_expected and all(k in call.get("args", {}) for k in arg_keys)
        record("tool_calling", need[:28], ok, str(call.get("tool"))[:40])
    except Exception as e:
        record("tool_calling", need[:28], False, type(e).__name__)

# ---------- RESUMEN ----------
from collections import Counter
cats, passed = Counter(), Counter()
for cat, name, ok in RESULTS:
    cats[cat] += 1
    passed[cat] += int(ok)
for cat in cats:
    print("SUMMARY|%s|%d|%d" % (cat, passed[cat], cats[cat]))
print("TOTAL|%d|%d" % (sum(passed.values()), sum(cats.values())))
print("SUITE DONE")
