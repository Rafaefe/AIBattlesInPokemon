"""
data.py -- construye el dataset de ajuste fino del Analista de tipos (Deliverable 4).

    python -m d4.data                  # escribe d4/data/{train,val}.jsonl, hand_check_sample.csv, stats.json

Rol del agente ajustado: (tipo atacante, tipo defensor) -> una de las 4 frases del juego.
Cada ejemplo es un par entrada/salida en formato chat, con el MISMO system prompt del
Analista (d3/prompts/analyst.v3.md) y una de varias redacciones de la pregunta.

Fuente y etiquetas:
  * Pares: los 14 x 14 = 196 pares (atacante, defensor) de los 14 tipos que usan los estados.
  * Salida correcta: regla determinista, la tabla de la Generacion I de d2/ground_truth.py
    (la misma del juez del D1-D3): x2 -> "super effective", x1 -> "normal damage",
    x0,5 -> "not very effective", x0 -> "no effect". NO hay salidas generadas por otro modelo.
  * Redacciones: 12 plantillas escritas por el equipo. 10 son de entrenamiento y 2 de
    validacion (curva de perdida en redacciones que el modelo no vio).

Separacion respecto de la evaluacion:
  * Ningun ejemplo contiene un estado de combate: la unidad de evaluacion del sistema son
    estados (100 del D2/D3 + 50 nuevos del D4) y aqui solo hay pares de tipos.
  * La pregunta EXACTA que el sistema le hace al Analista en la evaluacion
    ([answer_memory] de analyst.v3) no esta entre las plantillas: lo comprueba
    tests/test_d4.py::test_eval_prompt_never_in_training.
  * La tabla es un universo CERRADO de 196 hechos: todos los pares que aparecen en la
    evaluacion estan en el entrenamiento, con otras palabras. Eso es intencional (el
    objetivo es que el agente SEPA la tabla) y se declara en el documento.

Este modulo puede importar d2.ground_truth porque construye datos; el sistema de agentes
(d3/agents.py) sigue sin importarlo.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

from d2.ground_truth import single_effectiveness
from d3.prompting import load_prompt

DATA_DIR = Path(__file__).resolve().parent / "data"
TYPES = ["Normal", "Fire", "Water", "Grass", "Electric", "Ice", "Fighting",
         "Poison", "Ground", "Flying", "Psychic", "Bug", "Rock", "Ghost"]
PHRASE = {2.0: "super effective", 1.0: "normal damage", 0.5: "not very effective", 0.0: "no effect"}
ANALYST_PROMPT = "v3"
SEED = 20261128
HAND_CHECK_N = 40

# Las opciones aparecen en distinto orden en cada plantilla: el modelo no puede aprender
# una posicion, solo el hecho.
TRAIN_TEMPLATES: List[str] = [
    "How effective is {attack} against {defend} in Pokemon Red and Blue? "
    "Reply with one of: no effect, not very effective, normal damage, super effective.",
    "In Generation I, a {attack}-type move hits a {defend}-type Pokemon. What does the game say? "
    "Options: super effective / not very effective / normal damage / no effect.",
    "Attacking type: {attack}\nDefending type: {defend}\n"
    "Effectiveness (super effective, normal damage, not very effective, no effect):",
    "Type matchup, Gen I: {attack} attacking {defend}. "
    "Answer with one phrase: normal damage, super effective, no effect, not very effective.",
    "A wild {defend}-type Pokemon is hit by a {attack}-type attack. How effective is it? "
    "Choose: not very effective, no effect, super effective, normal damage.",
    "{attack} -> {defend}: which phrase does Pokemon Blue show? "
    "(super effective | normal damage | not very effective | no effect)",
    "What is the effectiveness of {attack}-type moves on {defend}-type Pokemon in Pokemon Red/Blue? "
    "Answer: super effective, normal damage, not very effective or no effect.",
    "Your Pokemon uses a {attack}-type move. The opponent is {defend}-type. Using the Generation I "
    "type chart, answer with exactly one phrase: no effect, normal damage, super effective, not very effective.",
    "Gen 1 type chart lookup.\nMove type: {attack}\nTarget type: {defend}\n"
    "Result (one of: super effective, not very effective, normal damage, no effect):",
    "Is a {attack}-type attack super effective, normal damage, not very effective, or no effect "
    "against a {defend}-type Pokemon in Generation I?",
]
VAL_TEMPLATES: List[str] = [
    "Pokemon Red and Blue. Attack type {attack}, defender type {defend}. Say how effective the "
    "attack is: normal damage, not very effective, super effective, or no effect.",
    "Effectiveness of a {attack} move against a {defend} Pokemon (Generation I rules)? "
    "Reply with exactly one: super effective, no effect, normal damage, not very effective.",
]


def label(attack: str, defend: str) -> str:
    return PHRASE[single_effectiveness(attack, defend)]


def build() -> Dict[str, List[Dict]]:
    system = load_prompt("analyst", ANALYST_PROMPT).render("system")
    splits: Dict[str, List[Dict]] = {"train": [], "val": []}
    for split, templates, prefix in (("train", TRAIN_TEMPLATES, "T"), ("val", VAL_TEMPLATES, "V")):
        for t_index, template in enumerate(templates, start=1):
            for attack in TYPES:
                for defend in TYPES:
                    answer = label(attack, defend)
                    splits[split].append({
                        "id": f"{prefix}{t_index:02d}-{attack}-{defend}",
                        "split": split, "template": f"{prefix}{t_index:02d}",
                        "attack": attack, "defend": defend,
                        "multiplier": single_effectiveness(attack, defend),
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": template.format(attack=attack, defend=defend)},
                                     {"role": "assistant", "content": answer}],
                    })
    return splits


def stats(splits: Dict[str, List[Dict]]) -> Dict:
    out = {"source": "Gen I type chart (d2/ground_truth.py), 14 x 14 type pairs",
           "labeling": "deterministic rule: multiplier -> game phrase; no model-generated outputs",
           "analyst_prompt": f"d3/prompts/analyst.{ANALYST_PROMPT}.md",
           "templates": {"train": len(TRAIN_TEMPLATES), "val": len(VAL_TEMPLATES)},
           "pairs": len(TYPES) ** 2}
    for split, rows in splits.items():
        out[split] = {"examples": len(rows),
                      "labels": dict(Counter(r["messages"][-1]["content"] for r in rows).most_common())}
    return out


def hand_check_sample(splits: Dict[str, List[Dict]], n: int = HAND_CHECK_N) -> List[Dict]:
    """Muestra fija para revisar A MANO contra una tabla de la Gen I independiente del codigo."""
    rows = splits["train"] + splits["val"]
    by_label: Dict[str, List[Dict]] = {}
    for r in rows:
        by_label.setdefault(r["messages"][-1]["content"], []).append(r)
    rng = random.Random(SEED)
    # estratificada: todas las clases raras aparecen (no solo "normal damage")
    quota = {"no effect": 5, "not very effective": 10, "super effective": 10}
    quota["normal damage"] = n - sum(quota.values())
    sample = []
    for phrase, k in quota.items():
        sample += rng.sample(by_label[phrase], k)
    rng.shuffle(sample)
    return sample


def write(out: Path = DATA_DIR) -> Dict:
    out.mkdir(parents=True, exist_ok=True)
    splits = build()
    for split, rows in splits.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = stats(splits)
    (out / "stats.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sample_path = out / "hand_check_sample.csv"
    if not sample_path.exists():          # no pisar la revision a mano ya hecha por el equipo
        with sample_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "attack", "defend", "dataset_label", "checked_label", "agrees", "checked_by"])
            for r in hand_check_sample(splits):
                w.writerow([r["id"], r["attack"], r["defend"], r["messages"][-1]["content"], "", "", ""])
    return info


if __name__ == "__main__":
    print(json.dumps(write(), indent=2, ensure_ascii=False))
