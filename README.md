# AIDA-2.6B · evaluación y dataset

Informe de evaluación del fine-tuning de personalidad de AIDA sobre **LFM2.5-2.6B** (QLoRA en una T4 gratuita de Colab), con el dataset de entrenamiento y los scripts que lo generan.

## Resultado global

**20/28 pruebas (71%)** en una suite propia inspirada en la mezcla pública de benchmarks de Artificial Analysis (no son sus pruebas oficiales).

| Categoría | Puntuación |
|---|---|
| Código | 4/4 |
| Contexto largo | 3/3 |
| Seguimiento de instrucciones | 5/6 |
| Matemáticas | 5/6 |
| Uso agéntico | 1/3 |
| Tool calling masivo | 2/6 |

Abre `aida_2_6b_eval_report.html` en el navegador para el informe con gráficos.

## Contenido

- `aida_2_6b_eval_report.html` — informe visual de resultados.
- `dataset.jsonl` — 131 ejemplos de diálogo con la personalidad de AIDA (formato `messages`, sin system prompt).
- `make_dataset.py` — genera el dataset a partir del registro de identidad.
- `cell_eval.py` / `cell_eval2.py` — suite de evaluación (código ejecutado de verdad, matemáticas exactas, instrucciones, needle-in-haystack, agente simulado y tool calling con 20 herramientas).
- `build_report.py` — genera el HTML desde los resultados.

## Ficha del modelo

- **Base:** LiquidAI/LFM2.5-2.6B
- **Método:** QLoRA 4-bit (Unsloth), r=16, alpha=32, lr=2e-4, 8 épocas, 264 pasos
- **Loss final:** 0.832
- **Entrenamiento:** ~3.5 min en Tesla T4 (15 GB VRAM)
- **Artefactos:** adapter LoRA (111 MB) y modelo mergeado 16-bit (5.39 GB) en el runtime de Colab / Drive del autor.

## Límites honestos

Con 28 pruebas, cada una pesa 3.6%. La ventana de contexto de la prueba quedó limitada a ~500 tokens. El modelo es un 2.6B: mantiene la persona y la identidad, pero comete errores de idioma y no razona como un modelo grande.

## AIDA-1.7B (Qwen3-1.7B) - en curso

Segunda version, pensada para correr en un PC de 4 GB de RAM (Qwen3-1.7B, Apache-2.0).

- Dataset grande: 2619 ejemplos (semillas + conversaciones encadenadas de 2-4 turnos), generado por `cell_bigdata.py`.
- Entrenamiento: QLoRA 4-bit, 2 epocas, `cell_train_qwen.py` (llego al paso 700/1114 antes de agotarse la cuota gratuita de GPU de Colab el 2026-12-08).
- Evaluacion comparativa: pendiente (`build_compare.py` la genera cuando haya resultados).

Para retomarlo: conectar GPU en Colab y resumir desde checkpoint-700 en `/content/qwen_aida`.
