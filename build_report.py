#!/usr/bin/env python3
# Genera el informe HTML de la evaluacion de AIDA-2.6B.
import os

MODEL = "AIDA-2.6B"
DATE = "2026-12-08"
BASE = "LiquidAI/LFM2.5-2.6B + QLoRA (r=16, alpha=32, 131 ejemplos, 8 epocas, loss 0.832)"
RUNTIME = "Google Colab gratis - Tesla T4 (15 GB VRAM), 12 GB RAM, 113 GB disco"

CATS = [
    ("codigo", "Codigo", 4, 4, "Funciones generadas y ejecutadas contra asserts reales."),
    ("contexto", "Contexto largo", 3, 3, "Aguja en pajar a 10%, 50% y 90% de profundidad (~500 tokens)."),
    ("instrucciones", "Seguimiento de instrucciones", 5, 6, "Restricciones de formato, conteo y letras prohibidas."),
    ("matematicas", "Matematicas", 5, 6, "Respuesta numerica exacta, sin margen."),
    ("agentico", "Uso agentico", 1, 3, "Entorno simulado: filesystem, calendario y busqueda."),
    ("tool_calling", "Tool calling masivo", 2, 6, "20 herramientas definidas; elegir la correcta con sus args en JSON."),
]

TESTS = [
    ("matematicas", "7*8+12", True, "68"),
    ("matematicas", "raiz de 169 + 5 al cubo", True, "138"),
    ("matematicas", "120 km en 1.5 h -> km/h", True, "80"),
    ("matematicas", "factorial de 5 entre 10", True, "12"),
    ("matematicas", "15% de 240", True, "36"),
    ("matematicas", "el doble de (17+8)", False, "respondio 52 (esperado 50)"),
    ("codigo", "funcion doble(x)", True, "asserts ok"),
    ("codigo", "es_palindromo(s)", True, "asserts ok"),
    ("codigo", "suma_lista(l) sin sum()", True, "asserts ok"),
    ("codigo", "fizz(n)", True, "asserts ok"),
    ("instrucciones", "responder exactamente PONG", True, "PONG"),
    ("instrucciones", "una sola palabra que empiece con A", True, "Ahorita."),
    ("instrucciones", "frase de exactamente 5 palabras", True, "Corrijo lo que me digas."),
    ("instrucciones", "describir un gato sin la letra 'o'", False, "uso 'o' en la respuesta"),
    ("instrucciones", "numero romano de 9", True, "IX"),
    ("instrucciones", "'acero' exactamente dos veces", True, "acero acero"),
    ("contexto", "aguja al 10%", True, "codigo recuperado"),
    ("contexto", "aguja al 50%", True, "clave recuperada"),
    ("contexto", "aguja al 90%", True, "responsable recuperado"),
    ("agentico", "filesystem: corregir error en un archivo", False, "uso formato de tool_call nativo, no el JSON pedido"),
    ("agentico", "calendario: agendar y contar eventos", False, "no completo la tarea"),
    ("agentico", "busqueda: moneda de Aurelia", True, "sol aurelio"),
    ("tool_calling", "enviar_email con sus args", False, "no emitio JSON valido"),
    ("tool_calling", "convertir_moneda con sus args", False, "no emitio JSON valido"),
    ("tool_calling", "consultar_clima", True, "consultar_clima"),
    ("tool_calling", "buscar_web", False, "no emitio JSON valido"),
    ("tool_calling", "crear_evento", False, "no emitio JSON valido"),
    ("tool_calling", "leer_pdf", True, "leer_pdf"),
]

total_p = sum(t[2] for t in TESTS)
total_n = len(TESTS)

def bar(p, n):
    pct = round(100 * p / n) if n else 0
    color = "#c9a227" if pct >= 75 else ("#b58900" if pct >= 50 else "#8b3a3a")
    return (f'<div class="bar-row"><div class="bar-label">{p}/{n} <span class="pct">{pct}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct}%;background:{color}"></div></div></div>')

rows = "".join(
    f'<tr class="{"pass" if ok else "fail"}"><td>{cat}</td><td>{name}</td>'
    f'<td class="tag">{"PASS" if ok else "FAIL"}</td><td>{det}</td></tr>'
    for cat, name, ok, det in TESTS
)

cats_html = "".join(
    f'<div class="card"><h3>{label}</h3>{bar(p, n)}<p>{desc}</p></div>'
    for key, label, p, n, desc in CATS
)

pct_total = round(100 * total_p / total_n)
html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>{MODEL} - Informe de evaluacion</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#050505; color:#e8e8e8; font-family: "Segoe UI", system-ui, sans-serif; }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 48px 24px 80px; }}
  header {{ border-bottom: 1px solid #1d1d1d; padding-bottom: 24px; margin-bottom: 32px; }}
  h1 {{ font-size: 40px; margin: 0 0 6px; letter-spacing: -0.5px; }}
  h1 span {{ color:#c9a227; }}
  .sub {{ color:#9a9a9a; font-size: 14px; }}
  .sub b {{ color:#d8d8d8; font-weight:600; }}
  .hero {{ display:flex; align-items:center; gap:32px; margin: 28px 0 40px; }}
  .ring {{ --v: {pct_total}; width:150px; height:150px; border-radius:50%; flex:0 0 auto;
           background: conic-gradient(#c9a227 calc(var(--v)*1%), #191919 0);
           display:flex; align-items:center; justify-content:center; }}
  .ring div {{ width:118px; height:118px; border-radius:50%; background:#050505; display:flex; flex-direction:column;
               align-items:center; justify-content:center; }}
  .ring b {{ font-size:34px; }}
  .ring small {{ color:#8a8a8a; }}
  .hero p {{ color:#bdbdbd; line-height:1.5; margin:0; }}
  h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 2px; color:#8a8a8a; margin: 40px 0 16px; }}
  .grid {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:14px; }}
  @media (max-width: 760px) {{ .grid {{ grid-template-columns: 1fr; }} .hero {{ flex-direction: column; align-items:flex-start; }} }}
  .card {{ background:#0b0b0b; border:1px solid #1a1a1a; border-radius:10px; padding:16px; }}
  .card h3 {{ margin:0 0 12px; font-size:15px; font-weight:600; }}
  .card p {{ color:#7d7d7d; font-size:12.5px; line-height:1.45; margin:10px 0 0; }}
  .bar-row {{ margin-bottom: 6px; }}
  .bar-label {{ font-size: 13px; color:#cfcfcf; margin-bottom:6px; }}
  .pct {{ color:#8a8a8a; }}
  .bar-track {{ height: 10px; background:#161616; border-radius: 6px; overflow:hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; }}
  table {{ width:100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{ text-align:left; color:#8a8a8a; font-weight:600; font-size:12px; text-transform:uppercase; letter-spacing:1px;
       padding: 8px 10px; border-bottom:1px solid #1d1d1d; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #121212; vertical-align: top; }}
  tr.fail td {{ background: #140b0b; }}
  .tag {{ font-family: ui-monospace, Menlo, monospace; font-size:12px; }}
  tr.pass .tag {{ color:#6f9f6f; }}
  tr.fail .tag {{ color:#b05555; }}
  .note {{ background:#0b0b0b; border-left: 3px solid #c9a227; padding: 14px 18px; color:#b5b5b5; font-size:13.5px;
           line-height:1.55; margin-top: 14px; }}
  .meta {{ color:#7d7d7d; font-size: 12.5px; line-height: 1.8; }}
  .meta b {{ color:#b9b9b9; font-weight:600; }}
  footer {{ margin-top: 56px; color:#5f5f5f; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{MODEL.split('-')[0]}<span>.</span>{MODEL.split('-')[1]}</h1>
    <div class="sub">Informe de evaluacion &middot; <b>{DATE}</b> &middot; base <b>LFM2.5-2.6B</b> afinada con la personalidad de AIDA</div>
  </header>

  <div class="hero">
    <div class="ring"><div><b>{pct_total}%</b><small>{total_p}/{total_n}</small></div></div>
    <p>
      Suite propia de estr&eacute;s autom&aacute;tico inspirada en la mezcla p&uacute;blica de benchmarks de
      Artificial Analysis (razonamiento, c&oacute;digo, matem&aacute;ticas, instrucciones, contexto, agentes y tool calling).
      No son sus pruebas oficiales: es una versi&oacute;n peque&ntilde;a y estricta, corregida por m&aacute;quina, sin jurados humanos.
      Todo corri&oacute; en una T4 gratuita de Colab.
    </p>
  </div>

  <h2>Por categoria</h2>
  <div class="grid">{cats_html}</div>

  <h2>Resultados detallados</h2>
  <table>
    <thead><tr><th>Categoria</th><th>Prueba</th><th>Resultado</th><th>Detalle</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>

  <h2>Metodologia y limites</h2>
  <div class="note">
    Generaci&oacute;n con temperature 0.2 (casi determinista) y correcci&oacute;n autom&aacute;tica:
    el c&oacute;digo se ejecuta de verdad contra asserts, las matem&aacute;ticas exigen el n&uacute;mero exacto,
    las instrucciones se validan con regex, el contexto usa 3 agujas a distintas profundidades
    (limitado a ~500 tokens por la ventana de carga de 1024), y el agentico corre sobre un entorno simulado
    con herramientas falsas. El tool calling exige el nombre exacto y los argumentos requeridos en JSON.
    Con 28 pruebas el margen de error es alto: cada punto vale 3.6%. T&oacute;malo como foto r&aacute;pida, no como certificado.
  </div>

  <h2>Ficha tecnica</h2>
  <p class="meta">
    <b>Modelo:</b> {MODEL}<br>
    <b>Base:</b> {BASE}<br>
    <b>Runtime:</b> {RUNTIME}<br>
    <b>Entrenamiento:</b> 264 pasos, 8 epocas, loss final 0.832, ~3.5 min de entrenamiento en la T4.<br>
    <b>Artefactos:</b> adapter LoRA 111 MB + modelo mergeado 16-bit 5.39 GB + dataset de 131 ejemplos.
  </p>

  <footer>Generado por AIDA &middot; suite propia, no oficial &middot; {DATE}</footer>
</div>
</body>
</html>
"""

base = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(base, "aida_2_6b_eval_report.html")
with open(path, "w", encoding="utf-8") as f:
    f.write(html)
print("HTML listo:", path, len(html), "chars")
