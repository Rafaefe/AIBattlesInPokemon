# Guion del video — Deliverable 4 (máx. 3:00)

Requisito: grabación de pantalla del sistema con el agente ajustado corriendo sobre entradas
reales, **con los mensajes entre agentes visibles**, y el **agente base y el ajustado sobre la
misma entrada**.

## Preparación (antes de grabar)

Abrir un notebook **nuevo y vacío** en Colab con GPU T4 y pegar las celdas de abajo.

> **No usar "Ejecutar todo" en `notebooks/D4_colab.ipynb`**: sus celdas 4–5 de la sección 4
> vuelven a entrenar y publican un commit nuevo en Hugging Face. Los pesos del link dejarían de
> ser los que produjeron las cifras reportadas (commit `0de62cd`).

Celda A (código):

```python
!git clone -q -b d4/finetune https://github.com/Rafaefe/AIBattlesInPokemon.git repo
%cd repo
!pip install -q -r requirements-d4.txt
!pip uninstall -q -y torchao
import sys, os; sys.path.insert(0, os.getcwd())
```

Celda B (adaptador desde Hugging Face, fijado al commit reportado):

```python
from d4.llm import AdapterModel
from d4.demo import show, load_case
from d2.states import fresh_case
llm = AdapterModel("Qwen/Qwen2.5-1.5B-Instruct", "rafaefe/qwen2.5-1.5b-gen1-type-analyst-lora",
                   adapter_revision="0de62cdead8ead1f889883cda8e719d859551a7d", prefix_cache=True)
```

Celda C (datos y curva):

```python
!head -n 2 d4/data/train.jsonl | cut -c1-600
from IPython.display import Image; Image("d4/training/loss_curve.png", width=650)
```

Celda D (estado nuevo para el sistema):

```python
_ = show(llm, fresh_case(753190), "seed753190", "ESTADO NUEVO | semilla 753190")
```

Celda E (donde el ajuste cambia la decisión):

```python
_ = show(llm, load_case("test4:2"), "test42", "CASO test4:2 (50 estados nuevos del D4)")
```

Celda F (tabla de resultados, ya versionada):

```python
!sed -n '1,16p' results_d4/summary.md
```

Celda G (caso de fallo del documento):

```python
_ = show(llm, load_case("holdout:11"), "fail_holdout11", "CASO DE FALLO holdout:11")
```

Ejecutar A–G una vez para comprobar que todo corre. Luego `Entorno de ejecución → Reiniciar` no
es necesario: grabar volviendo a ejecutar C–G (el modelo ya queda cargado).

Tener abiertas además dos pestañas: el documento PDF (grafo) y la página del modelo en Hugging Face.

## Guion

| Tiempo | Pantalla | Qué se dice |
|---|---|---|
| 0:00–0:20 | Grafo del documento (Analista marcado ★) | "Misma tarea de los D1 a D3. El D2 mostró que Qwen 1.5B no sabe la tabla de tipos; el D3 se la dio por recuperación, a 52 llamadas por estado. Ahora ajustamos con LoRA solo el Analista de tipos; el Coordinador sigue con el modelo base." |
| 0:20–0:40 | Celda C (datos) y la página de Hugging Face | "1.960 ejemplos: 196 pares de tipos por 10 redacciones, etiquetados con la tabla de la Generación I, sin otro modelo, y revisamos 40 a mano: coinciden los 40. La pregunta que usa el sistema no está en los datos. El adaptador está publicado aquí." |
| 0:40–0:55 | Celda C (curva) | "369 pasos, 40 minutos en una T4. La pérdida de validación, en redacciones no vistas, baja de 1,66 a 0,046." |
| 0:55–1:30 | Celda D, mensajes en vivo | "Estado nuevo, mismos mensajes, primero con el Analista base y después con el ajustado. Contra Fighting, el base dice que Flying es poco efectivo; el ajustado dice súper efectivo, que es lo correcto. Aquí ambos eligen MOVE_1, pero el base acierta con un hecho equivocado." |
| 1:30–2:05 | Celda E | "Aquí el hecho sí cambia la decisión. El base cree que un ataque Ground afecta a un Flying y lo elige: no hace daño. El ajustado responde 'no effect' y elige el movimiento correcto." |
| 2:05–2:30 | Celda F | "En 150 estados, 50 de ellos nuevos: el mismo sistema con el Analista base acierta 46 %, ajustado 84,7 %. El D3 llega a 79,3 % con siete veces más llamadas; esa diferencia de exactitud no es significativa." |
| 2:30–2:55 | Celda G | "Todavía falla: el ajustado dice que Electric contra Water es poco efectivo, cuando es súper efectivo, y descarta Thunder. Es uno de los 6 pares de 196 que no aprendió. El resto de los fallos son sobre todo del Coordinador, que no ajustamos." |
| 2:55–3:00 | README del repositorio | "Datos, script, prompts y trazas están en el repositorio." |

## Al terminar

- Cortar las esperas para no pasar de **3:00**.
- Subir a YouTube como **no listado** o a Drive con "cualquiera con el enlace" y probarlo en una
  ventana de incógnito.
- Poner el link en `README.md` (`VIDEO_PENDIENTE`) y en `\VIDEO` de `report/deliverable4_es.tex`
  (línea 11), recompilar el PDF y comprobar que sigue siendo **una** página.

Reproducir un estado sin notebook: `python -m d4.demo --adapter <repo> --seed 753190` o
`--replay test4:2`.
