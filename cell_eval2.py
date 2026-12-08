# --- retomar tras el crash: agente busqueda (tolerante a kwargs) ---
def _buscar2(**k):
    q = k.get("query") or k.get("q") or str(k)
    return _buscar(q)

run_agent("busqueda", "buscar(query)",
          "Averigua cual es la moneda oficial de Aurelia usando la herramienta.",
          {"buscar": _buscar2,
           "_check": lambda r: ("aurelio" in r.lower(), r[:40])})

if "RESULTS" not in globals():
    RESULTS = []
RESULTS = [r for r in RESULTS if r[0] != "tool_calling"]

TOOLS = {
    "enviar_email": ["destinatario", "asunto", "cuerpo"], "crear_evento": ["titulo", "fecha"],
    "buscar_web": ["query"], "generar_imagen": ["prompt"], "traducir_texto": ["texto", "idioma"],
    "resumir_documento": ["documento"], "convertir_moneda": ["monto", "desde", "hacia"],
    "calcular_impuesto": ["monto", "tasa"], "leer_pdf": ["ruta"], "descargar_archivo": ["url"],
    "subir_archivo": ["ruta", "destino"], "consultar_clima": ["ciudad"], "reservar_vuelo": ["origen", "destino", "fecha"],
    "pedir_taxi": ["origen", "destino"], "hacer_llamada": ["numero"], "enviar_sms": ["numero", "mensaje"],
    "programar_recordatorio": ["texto", "cuando"], "comprimir_archivos": ["rutas"], "ejecutar_sql": ["consulta"],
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

from collections import Counter
cats, passed = Counter(), Counter()
for cat, name, ok in RESULTS:
    cats[cat] += 1
    passed[cat] += int(ok)
for cat in cats:
    print("SUMMARY|%s|%d|%d" % (cat, passed[cat], cats[cat]))
print("TOTAL|%d|%d" % (sum(passed.values()), sum(cats.values())))
print("SUITE2 DONE")
