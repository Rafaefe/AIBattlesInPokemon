"""
report.py -- cifras del D4 a partir de results_d4/ (no carga el modelo).

    python -m d4.report results_d4

Escribe results_d4/summary.md y summary.json: exactitud por sistema en cada conjunto y en
los 150 estados, tests pareados (McNemar exacto), el Analista solo (196 pares, base vs
ajustado), diagnostico por agente y los fallos del sistema ajustado con su causa.
La tabla verdadera se usa aqui SOLO para juzgar.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

from d2.ground_truth import single_effectiveness
from d2.report import paired_test, strategy_table
from d3.report import agent_diagnostics, failures, load_all, pooled, wrong_by_defender

LABELS = {
    "direct": "D1 B0 prompt directo (baseline)",
    "notype": "H sin modelo (ignora tipos)",
    "decomposed_words": "D2 S2 descomposicion",
    "agents_full": "D3 agentes con recuperacion y Verificador",
    "agents_memory": "Control D4: Analista base de memoria",
    "agents_ft": "D4: Analista ajustado (LoRA)",
}
ORDER = list(LABELS)
FT, CONTROL = "agents_ft", "agents_memory"
AGENT_SYSTEMS = ["agents_full", CONTROL, FT]
PAIRS = [(FT, CONTROL), (FT, "agents_full"), (FT, "decomposed_words"), (FT, "direct"), (FT, "notype"),
         ("agents_full", "direct"), (CONTROL, "direct")]


def table(rows: List[Dict]) -> Dict[str, Dict]:
    t = strategy_table(rows)
    return {n: {**t[n], "label": LABELS[n]} for n in ORDER if n in t}


def comparisons(rows: List[Dict]) -> List[Dict]:
    out = []
    for a, b in PAIRS:
        test = paired_test(rows, a, b)
        if test:
            out.append(test)
    return out


def fact_changes(rows: List[Dict]) -> Dict[str, int]:
    """Mismos estados, mismo plan: hechos que el ajuste corrige o dana frente al control."""
    ctrl = {r["case_id"]: r for r in rows if r["strategy"] == CONTROL}
    fixed = broken = 0
    for r in rows:
        if r["strategy"] != FT or r["case_id"] not in ctrl:
            continue
        before = {(f["move"], f["attack"], f["defend"]): f["multiplier"] for f in ctrl[r["case_id"]]["trace"].get("facts", [])}
        for f in r["trace"].get("facts", []):
            key = (f["move"], f["attack"], f["defend"])
            if key in before:
                truth = single_effectiveness(f["attack"], f["defend"])
                fixed += f["multiplier"] == truth and before[key] != truth
                broken += f["multiplier"] != truth and before[key] == truth
    return {"facts_fixed": fixed, "facts_broken": broken}


def _ci(row: Dict) -> str:
    lo, hi = row["acc_ci95"]
    return f"{row['acc_pct']}% [{lo:.0f}–{hi:.0f}]"


def build_report(results_dir="results_d4") -> str:
    out = Path(results_dir)
    sets = load_all(out)
    if not sets:
        return f"(sin resultados en {results_dir})"
    allp = pooled(sets)
    groups = {**sets, "all": allp}
    tables = {k: table(v["rows"]) for k, v in groups.items()}
    facts = json.loads((out / "facts.json").read_text(encoding="utf-8")) if (out / "facts.json").exists() else None
    meta = next((v["meta"] for v in sets.values() if v["meta"].get("model")), {})
    summary = {
        "sets": {k: {"n_states": len(v["cases"]), "seed": v["meta"].get("seed")} for k, v in sets.items()},
        "model": meta.get("model"),
        "tables": tables,
        "comparisons": {k: comparisons(v["rows"]) for k, v in groups.items()},
        "facts": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in facts["models"].items()} if facts else None,
        "facts_always_normal_pct": facts["always_normal_pct"] if facts else None,
        "agents": agent_diagnostics(allp["rows"], allp["cases"], [s for s in AGENT_SYSTEMS
                                                                   if any(r["strategy"] == s for r in allp["rows"])]),
        "fact_changes_vs_control": fact_changes(allp["rows"]),
        "wrong_by_defender": {s: wrong_by_defender(allp["rows"], s) for s in AGENT_SYSTEMS},
        "failures_ft": failures(allp["rows"], allp["cases"], FT),
        "failures_control": len(failures(allp["rows"], allp["cases"], CONTROL)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    n_all = len(allp["cases"])
    L = ["# Resultados Deliverable 4", ""]
    if summary["model"]:
        m = summary["model"]
        L.append(f"- Modelo base (todos los agentes): `{m.get('model_id')}`, {m.get('device')} {m.get('gpu') or ''} "
                 f"{m.get('dtype')}; Analista ajustado: adaptador `{m.get('adapter')}` @ `{str(m.get('adapter_revision'))[:10]}`")
    L.append("- Conjuntos: " + ", ".join(f"{k} (semilla {v['seed']}, n={v['n_states']})" for k, v in summary["sets"].items()))
    L += ["- Correcto = la accion coincide con max(potencia x precision x STAB x efectividad Gen I), igual que D1-D3", "",
          "## 1. Exactitud (mismos estados, mismo criterio)", "",
          "| Sistema | " + " | ".join(groups) + " | llamadas/estado | s/estado |",
          "|---|" + "---:|" * (len(groups) + 2)]
    for n in tables["all"]:
        cells = [(_ci(tables[g][n]) if n in tables[g] else "–") for g in groups]
        t = tables["all"][n]
        L.append(f"| {LABELS[n]} | " + " | ".join(cells) + f" | {t['llm_calls_per_state']} | {t['seconds_per_state']} |")
    for g in ("all", "test4"):
        if g in summary["comparisons"]:
            L += ["", f"## 2{'a' if g == 'all' else 'b'}. Tests pareados, {g} (McNemar exacto)", ""]
            for c in summary["comparisons"][g]:
                L.append(f"- {LABELS[c['a']]} vs {LABELS[c['b']]}: gana {c['a_right_b_wrong']}, "
                         f"pierde {c['b_right_a_wrong']}, p = {c['p_value']:.3g}")
    if summary["facts"]:
        L += ["", "## 3. El Analista solo: 196 pares, prompt del sistema (no visto en el entrenamiento)", "",
              "| Analista | correctos | x2 | x1 | x0.5 | x0 | respuestas |", "|---|---:|---:|---:|---:|---:|---|"]
        for k, v in summary["facts"].items():
            b = v["by_true_multiplier"]
            L.append(f"| {k} | {v['correct']}/196 ({v['accuracy_pct']}%) | {b.get('x2', '-')} | {b.get('x1', '-')} | "
                     f"{b.get('x0.5', '-')} | {b.get('x0', '-')} | {v['answers']} |")
        L.append(f"\nResponder siempre 'normal damage' acierta {summary['facts_always_normal_pct']}%.")
        ft_wrong = summary["facts"].get("finetuned", {}).get("wrong", [])
        L.append(f"Errores del Analista ajustado ({len(ft_wrong)}): " + ("; ".join(ft_wrong) or "ninguno"))
    L += ["", f"## 4. Diagnostico por agente ({n_all} estados)", "",
          "| Sistema | hechos ok | siempre x1 | plan incompleto | final != calculadora | llamadas |",
          "|---|---:|---:|---:|---:|---:|"]
    for n, a in summary["agents"].items():
        L.append(f"| {LABELS[n]} | {a['facts_right_pct']}% | {a['always_x1_right_pct']}% | {a['states_plan_missed_a_move']} | "
                 f"{a['states_final_differs_from_calculator']} | {a['llm_calls_per_state']} |")
    fc = summary["fact_changes_vs_control"]
    L += ["", f"Ajustado vs control (mismos hechos): corrige {fc['facts_fixed']}, daña {fc['facts_broken']}.",
          "Hechos erroneos por tipo defensor: " + "; ".join(f"{LABELS[s]}: {w or 'ninguno'}"
                                                            for s, w in summary["wrong_by_defender"].items())]
    L += ["", f"## 5. Fallos del sistema ajustado ({len(summary['failures_ft'])}; control: {summary['failures_control']})", ""]
    for f in summary["failures_ft"]:
        L.append(f"- {f['case_id']} ({f['difficulty']}): eligio {f['chosen']}, correcto {f['reference']}, "
                 f"regret {f['regret']} — {f['cause']}" + (f": {'; '.join(f['wrong_facts'])}" if f["wrong_facts"] else ""))
    text = "\n".join(L) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(build_report(sys.argv[1] if len(sys.argv) > 1 else "results_d4"))
