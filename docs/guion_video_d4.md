# Guion del video — Deliverable 4 (máx. 3:00)

Requisito: grabación de pantalla del sistema con el agente ajustado corriendo sobre entradas
reales, **con los mensajes entre agentes visibles**, y el **agente base y el ajustado sobre la
misma entrada**. Todo sale de `notebooks/D4_colab.ipynb` (T4) o de `python -m d4.demo`.

Antes de grabar: correr las celdas 1–5 del notebook (código, tests, carga del adaptador
**desde Hugging Face**). No grabar el entrenamiento completo: mostrar la curva ya generada.

| Tiempo | Pantalla | Qué se dice |
|---|---|---|
| 0:00–0:20 | Grafo del documento (Analista marcado ★) | "Misma tarea del D1–D3. El D2 mostró que Qwen2.5-1.5B no sabe la tabla de tipos; el D3 se la dio por recuperación, a 53 llamadas por estado. En el D4 ajustamos solo el Analista de tipos con LoRA; el Coordinador sigue con el modelo base." |
| 0:20–0:40 | `d4/data/train.jsonl` (2–3 líneas) y la página de Hugging Face | "1.960 pares entrada/salida: 196 pares de tipos × 10 redacciones, etiquetados con la tabla Gen I, sin otro modelo. La pregunta que usa el sistema no está en los datos. El adaptador está publicado aquí." |
| 0:40–0:55 | `d4/training/loss_curve.png` | "Entrenamiento en una T4: N minutos, la pérdida de validación en redacciones no vistas baja de X a Y." |
| 0:55–2:05 | Celda 8: `show(...)` sobre un estado **nuevo** (semilla del reloj) | Dejar que se impriman los mensajes. "Mismo estado, primero el Analista base: el Coordinador le pasa cada par… responde 'normal damage' aquí, que en Gen I es ×2. Ahora el mismo sistema con el Analista ajustado: … El juez, con la tabla verdadera, marca quién acertó." |
| 2:05–2:35 | Celda 7: tabla de `results_d4/summary.md` | "En 150 estados (50 nuevos del D4): control X %, ajustado Y %, D3 Z % con 10 veces más llamadas." |
| 2:35–3:00 | Celda 9: el caso de fallo | "Dónde todavía falla: … la traza queda en `traces/`." |

Reproducir un estado del video: `python -m d4.demo --adapter <repo> --seed <semilla>`.
