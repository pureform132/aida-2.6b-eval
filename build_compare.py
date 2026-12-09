#!/usr/bin/env python3
# Informe comparativo AIDA-2.6B (LFM) vs AIDA-1.7B (Qwen3).
import os

DATE = "2026-12-08"

LFM = {
    "name": "AIDA-2.6B", "base": "LFM2.5-2.6B", "runtime": "T4 15GB - QLoRA 4-bit",
    "cats": {"codigo": (4, 4), "contexto": (3, 3), "instrucciones": (5, 6), "matematicas": (5, 6), "agentico": (1, 3), "tool_calling": (2, 6)},
}

QWEN = {
    "name": "AIDA-1.7B", "base": "Qwen3-1.7B", "runtime": "T4 15GB - QLoRA 4-bit",
    "cats": {"codigo": (1, 4), "contexto": (3, 3), "instrucciones": (0, 6), "matematicas": (4, 6), "agentico": (0, 3), "tool_calling": (0, 6)},
}

CAT_LABEL = {
    "codigo": "Codigo", "contexto": "Contexto largo", "instrucciones": "Instrucciones",
    "matematicas": "Matematicas", "agentico": "Uso agentico", "tool_calling": "Tool calling masivo",
}

def pct(p, n):
    return round(100 * p / n) if n else 0

def total(m):
    p = sum(v[0] for v in m["cats"].values())
    n = sum(v[1] for v in m["cats"].values())
    return p, n

def bar_row(label, p, n, color):
    q = pct(p, n)
    return (f'<div class="bar-row"><div class="bar-label"><span>{label}</span><span class="pct">{p}/{n} &middot; {q}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{q}%;background:{color}"></div></div></div>')

cat_blocks = ""
for key in CAT_LABEL:
    l = LFM["cats"].get(key, (0, 0))
    q = QWEN["cats"].get(key, (0, 0))
    cat_blocks += (
        f'<div class="card"><h3>{CAT_LABEL[key]}</h3>'
        + bar_row("AIDA-2.6B", l[0], l[1], "#c9a227")
        + bar_row("AIDA-1.7B", q[0], q[1], "#6f89b8")
        + "</div>"
    )

lp, ln = total(LFM)
qp, qn = total(QWEN)
verdict = ""
if qn and lp and qp:
    if qp / qn > lp / ln:
        verdict = f"AIDA-1.7B gana la comparacion global: {pct(qp, qn)}% frente a {pct(lp, ln)}%."
    elif lp / ln > qp / qn:
        verdict = f"AIDA-2.6B gana la comparacion global: {pct(lp, ln)}% frente a {pct(qp, qn)}%."
    else:
        verdict = "Empate tecnico en el global. Mira las categorias."

html = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>AIDA - Comparativa 2.6B vs 1.7B</title>
<style>
 :root {{ color-scheme: dark; }}
 * {{ box-sizing: border-box; }}
 body {{ margin:0; background:#050505; color:#e8e8e8; font-family:"Segoe UI",system-ui,sans-serif; }}
 .wrap {{ max-width: 980px; margin:0 auto; padding:48px 24px 80px; }}
 header {{ border-bottom:1px solid #1d1d1d; padding-bottom:24px; margin-bottom:32px; }}
 h1 {{ font-size:38px; margin:0 0 6px; letter-spacing:-0.5px; }}
 h1 span {{ color:#c9a227; }}
 .sub {{ color:#9a9a9a; font-size:14px; }}
 .sub b {{ color:#d8d8d8; }}
 .score {{ display:flex; gap:20px; margin:28px 0 40px; flex-wrap:wrap; }}
 .big {{ flex:1; min-width:220px; background:#0b0b0b; border:1px solid #1a1a1a; border-radius:12px; padding:20px; }}
 .big .n {{ font-size:34px; font-weight:700; }}
 .big .m {{ color:#8a8a8a; font-size:12.5px; margin-top:4px; }}
 .gold {{ color:#c9a227; }} .blue {{ color:#6f89b8; }}
 .verdict {{ background:#0b0b0b; border-left:3px solid #c9a227; padding:14px 18px; color:#c9c9c9; margin-bottom:36px; }}
 h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:2px; color:#8a8a8a; margin:36px 0 14px; }}
 .grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; }}
 @media (max-width:760px) {{ .grid {{ grid-template-columns:1fr; }} }}
 .card {{ background:#0b0b0b; border:1px solid #1a1a1a; border-radius:10px; padding:16px; }}
 .card h3 {{ margin:0 0 12px; font-size:14.5px; }}
 .bar-row {{ margin-bottom:8px; }}
 .bar-label {{ display:flex; justify-content:space-between; font-size:12px; color:#bdbdbd; margin-bottom:4px; }}
 .pct {{ color:#8a8a8a; }}
 .bar-track {{ height:9px; background:#161616; border-radius:6px; overflow:hidden; }}
 .bar-fill {{ height:100%; border-radius:6px; }}
 .note {{ color:#8a8a8a; font-size:12.5px; line-height:1.6; }}
 footer {{ margin-top:56px; color:#5f5f5f; font-size:12px; }}
</style></head><body><div class="wrap">
<header>
 <h1>AIDA<span>.</span> comparativa</h1>
 <div class="sub">Misma personalidad, dos cerebros &middot; <b>{DATE}</b> &middot; misma suite de pruebas</div>
</header>
<div class="score">
 <div class="big"><div class="n gold">{pct(lp, ln)}%</div><div class="m">AIDA-2.6B &middot; LFM2.5-2.6B &middot; {lp}/{ln}</div></div>
 <div class="big"><div class="n blue">{pct(qp, qn) if qn else "-"}%</div><div class="m">AIDA-1.7B &middot; Qwen3-1.7B &middot; {qp}/{qn if qn else "-"}</div></div>
</div>
<div class="verdict">{verdict}</div>
<h2>Por categoria</h2>
<div class="grid">{cat_blocks}</div>
<h2>Fichas</h2>
<p class="note">
 Entrenamiento: QLoRA 4-bit, r=16, alpha=32, lr=2e-4, fp16, T4 gratuita de Colab.<br>
 AIDA-2.6B: 131 ejemplos &times; 8 epocas (264 pasos), loss 0.832.<br>
 AIDA-1.7B: 2619 ejemplos (semillas + conversaciones encadenadas), 2 epocas, loss del run en el repo.<br>
 Generacion a temperature 0.2 y correccion automatica (asserts ejecutados, numeros exactos, regex, needle-in-haystack, entorno simulado, 20 herramientas).
</p>
<footer>Generado por AIDA &middot; suite propia, no oficial &middot; {DATE}</footer>
</div></body></html>
"""

base = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(base, "aida_comparativa.html")
with open(path, "w", encoding="utf-8") as f:
    f.write(html)
print("HTML comparativo listo:", path)
