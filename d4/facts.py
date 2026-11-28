"""
facts.py -- el Analista de tipos SOLO, base vs ajustado, en los 196 pares de la tabla.

Usa exactamente el prompt que usa el sistema (d3/prompts/analyst.v3.md, [answer_memory]),
que no esta en los datos de entrenamiento. La tabla verdadera se usa solo para juzgar.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict

from d2.ground_truth import single_effectiveness
from d3.agents import MULTIPLIER, PHRASES
from d3.prompting import load_prompt
from d4.data import TYPES


def ask(llm, prompt, attack: str, defend: str) -> Dict:
    answer, probs = llm.choose(prompt.render("answer_memory", attack=attack, defend=defend, feedback=""),
                               PHRASES, system=prompt.render("system"))
    return {"answer": answer, "p": probs[answer]}


def evaluate_facts(llm) -> Dict:
    """llm: d4.llm.AdapterModel (llm = base, llm.finetuned = ajustado)."""
    prompt = load_prompt("analyst", "v3")
    out = {"prompt": prompt.describe(), "pairs": len(TYPES) ** 2, "models": {}}
    for label, model in (("base", llm), ("finetuned", llm.finetuned)):
        rows, by_truth, answers = [], defaultdict(Counter), Counter()
        for attack in TYPES:
            for defend in TYPES:
                truth = single_effectiveness(attack, defend)
                r = ask(model, prompt, attack, defend)
                ok = MULTIPLIER[r["answer"]] == truth
                rows.append({"attack": attack, "defend": defend, "truth": truth, **r, "correct": ok})
                by_truth[f"x{truth:g}"]["right" if ok else "wrong"] += 1
                answers[r["answer"]] += 1
        right = sum(r["correct"] for r in rows)
        out["models"][label] = {
            "correct": right, "accuracy_pct": round(100 * right / len(rows), 1),
            "by_true_multiplier": {k: f"{v['right']}/{v['right'] + v['wrong']}" for k, v in sorted(by_truth.items())},
            "answers": dict(answers.most_common()),
            "wrong": [f"{r['attack']}->{r['defend']}: '{r['answer']}' (Gen I x{r['truth']:g})"
                      for r in rows if not r["correct"]],
            "rows": rows,
        }
    out["always_normal_pct"] = round(100 * sum(single_effectiveness(a, d) == 1.0
                                               for a in TYPES for d in TYPES) / len(TYPES) ** 2, 1)
    return out
