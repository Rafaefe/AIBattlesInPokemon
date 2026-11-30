"""
evaluate.py -- Deliverable 4: el sistema con el Analista ajustado frente a los sistemas del
D1-D3 y al control, sobre los mismos estados y con el mismo criterio de correccion.

    python -m d4.evaluate --adapter <usuario>/<repo>              # 150 estados x 5 sistemas + hechos
    python -m d4.evaluate --adapter d4/adapter --sets orig --n 5  # prueba corta con el adaptador local

Conjuntos de estados:
    orig      semilla 20260830  los 50 del D1/D2/D3
    holdout   semilla 20260927  los 50 nuevos del D2 (tambien en el D3)
    test4     semilla 20261128  50 estados NUEVOS del D4, fijados antes de entrenar y nunca
                                usados para ajustar prompts, datos ni hiperparametros

Sistemas (todos con Qwen2.5-1.5B-Instruct; solo agents_ft cambia pesos, y solo en el Analista):
    direct            D1  prompt directo (baseline)
    decomposed_words  D2  S2, descomposicion en palabras
    agents_full       D3  Coordinador + Analista con recuperacion + Verificador
    agents_memory     control D4: el sistema del D4 con el Analista BASE (de memoria)
    agents_ft         D4  el mismo sistema con el Analista AJUSTADO (LoRA)
    (H, la calculadora que ignora los tipos, la agrega el reporte sin modelo)

Ademas mide el Analista solo (d4/facts.py): los 196 pares con la pregunta del sistema.
Escribe results_d4/<conjunto>/ (decisiones, trazas de todos los estados, run_meta.json),
results_d4/facts.json y results_d4/summary.{md,json}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from d2.evaluate import DEFAULT_MODEL
from d3.agents import CONFIGS, run_agents
from d3.evaluate import SETS as D3_SETS
from d3.evaluate import decide as d3_decide
from d3.evaluate import run as d3_run

SETS = {**D3_SETS, "test4": 20261128}
SYSTEMS = ["direct", "decomposed_words", "agents_full", "agents_memory", "agents_ft"]
OUT = Path("results_d4")


def decide(llm, name: str, case: Dict, keep_prompts: bool = False):
    """Todo corre con el modelo base salvo el Analista de agents_ft, que recibe llm.finetuned."""
    if name == "agents_ft":
        return run_agents(llm, case, CONFIGS["ft"], keep_prompts=keep_prompts, analyst_llm=llm.finetuned)
    return d3_decide(llm, name, case, keep_prompts=keep_prompts)


def run(llm, set_name: str, n: int = 50, systems=SYSTEMS, out: Path = OUT, progress: bool = True) -> Path:
    return d3_run(llm, set_name, n=n, systems=systems, out=out, progress=progress,
                  decider=decide, seed=SETS[set_name])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", required=True, help="repo de Hugging Face o carpeta local del adaptador")
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--sets", default="orig,holdout,test4")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    from d4.facts import evaluate_facts
    from d4.llm import AdapterModel
    from d4.report import build_report

    llm = AdapterModel(args.model, args.adapter, adapter_revision=args.adapter_revision,
                       dtype=args.dtype, prefix_cache=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    facts = evaluate_facts(llm)
    (out / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for set_name in [s.strip() for s in args.sets.split(",") if s.strip()]:
        run(llm, set_name, n=args.n, systems=systems, out=out)
    print(build_report(out))


if __name__ == "__main__":
    main()
