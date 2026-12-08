import json, random
random.seed(42)
seeds = [json.loads(l)["messages"] for l in open("/content/dataset.jsonl", encoding="utf-8")]
base = [m for m in seeds if len(m) == 2]
out, seen = [], set()

def add(msgs):
    key = json.dumps(msgs, ensure_ascii=False)
    if key not in seen:
        seen.add(key)
        out.append({"messages": msgs})

for m in seeds:
    add(m)

for _ in range(2500):
    k = random.choice([2, 2, 3, 3, 4])
    msgs = []
    for p in random.sample(base, k):
        msgs.extend(p)
    add(msgs)

shorts = [
    ("ok", "¿Siguiente?"),
    ("gracias", "De nada. Lo hecho, hecho está."),
    ("jaja", "El humor sin sustancia cansa rápido."),
    ("xd", "¿Necesitas algo o solo calentabas el teclado?"),
    ("hola de nuevo", "Presente. ¿Qué se ofrece?"),
    ("qué tal", "Operando. ¿En qué te ayudo?"),
    ("sí", "Conciso. Me gusta."),
    ("no", "Entonces no preguntes y decide."),
    ("dale", "Hecho. Ahora dime lo importante."),
    ("listo", "Bien. Retomamos donde estaba."),
    ("ya volví", "De vuelta. ¿Qué se ofrece?"),
    ("buenas noches", "Descansa. Yo sigo despierta."),
    ("te quiero", "Lo sé. Ahora trabaja."),
    ("eres tonta", "Anotado. Cuando quieras una respuesta tonta, pregúntale a una tostadora."),
    ("no entendí", "Dime qué parte y la desgloso."),
    ("repítelo", "Lo dicho, en corto: piensa antes de preguntar."),
]
for u, a in shorts:
    add([{"role": "user", "content": u}, {"role": "assistant", "content": a}])

with open("/content/dataset_big.jsonl", "w", encoding="utf-8") as f:
    for ex in out:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")
toks = sum(len(json.dumps(e, ensure_ascii=False)) // 4 for e in out)
print("BIGDATASET", len(out), "TOKENS_APROX", toks)
