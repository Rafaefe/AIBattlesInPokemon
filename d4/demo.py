"""
demo.py -- el video del D4: el MISMO estado con el Analista base y con el Analista ajustado,
cada mensaje entre agentes impreso cuando ocurre.

    python -m d4.demo --adapter <usuario>/<repo>                 # estado NUEVO (semilla del reloj)
    python -m d4.demo --adapter <usuario>/<repo> --seed 482913   # reproduce un estado del video
    python -m d4.demo --adapter <usuario>/<repo> --replay test4:7 # un estado de la evaluacion
    python -m d4.demo --adapter <usuario>/<repo> --replay orig:32 --with-d3

Las trazas completas (prompts incluidos) quedan en traces/d4_<estado>_<sistema>.json.
La respuesta correcta se calcula al final con la tabla verdadera, solo para juzgar.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

from d2.demo import BAD, BOLD, DIM, END, _mark, _move_label
from d2.ground_truth import single_effectiveness
from d2.render import state_text
from d2.states import fresh_case, generate_cases, public_view
from d3.demo import print_message
from d4.evaluate import SETS, decide

TRACE_DIR = Path("traces")
TITLES = {"agents_memory": "CONTROL: Analista BASE (Qwen2.5-1.5B-Instruct, de memoria)",
          "agents_ft": "D4: Analista AJUSTADO (mismo modelo + adaptador LoRA)",
          "agents_full": "D3: Analista base con recuperacion + Verificador"}


def run_one(llm, visible: Dict, system: str):
    print(f"\n{BOLD}[{system}] {TITLES[system]} - mensajes en vivo{END}")
    t0 = time.perf_counter()
    from d3.agents import CONFIGS, run_agents
    cfg = CONFIGS[system[len("agents_"):]]
    d = run_agents(llm, visible, cfg, keep_prompts=True, on_message=print_message,
                   analyst_llm=llm.finetuned if cfg.finetuned else None)
    print(f"  accion          : {_move_label(visible, d.strict_action)}   "
          f"{DIM}({d.llm_calls} llamadas al modelo, {time.perf_counter() - t0:.1f}s){END}")
    return d


def show(llm, case: Dict, tag: str, header: str, with_d3: bool = False) -> Dict:
    visible = public_view(case)
    print(f"{BOLD}{'=' * 78}\n{header}\n{'=' * 78}{END}")
    print(state_text(visible))
    systems = ["agents_memory", "agents_ft"] + (["agents_full"] if with_d3 else [])
    results = {s: run_one(llm, visible, s) for s in systems}
    base = decide(llm, "direct", visible)

    reference = case["reference_action"]
    print(f"\n{BOLD}JUEZ (tabla Gen I verdadera, fuera del sistema){END}")
    print(f"  accion optima   : {_move_label(case, reference)}   scores {case['reference_scores']}")
    print(f"  B0 (D1) {_mark(base.interpreted_action == reference)}   " +
          "   ".join(f"{s} {_mark(d.strict_action == reference)}" for s, d in results.items()))
    for s, d in results.items():
        for f in d.trace["facts"]:
            truth = single_effectiveness(f["attack"], f["defend"])
            if f["multiplier"] != truth:
                print(f"  {BAD}{s}: hecho erroneo{END}  {f['move']} {f['attack']} -> {f['defend']}: "
                      f"'{f['answer']}' (x{f['multiplier']:g}); en Gen I es x{truth:g}")

    TRACE_DIR.mkdir(exist_ok=True)
    for s, d in results.items():
        path = TRACE_DIR / f"d4_{tag}_{s}.json"
        path.write_text(json.dumps({"state": tag, "system": s, "case": visible, "reference_action": reference,
                                    "action": d.strict_action, "baseline_action": base.interpreted_action,
                                    "analyst_model": d.trace.get("analyst_model"), "adapter": llm.adapter,
                                    "adapter_revision": llm.adapter_revision, "facts": d.trace["facts"],
                                    "prompts": d.trace["prompts"], "messages": d.trace["messages"]},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {DIM}traza: {path}{END}")
    return {"results": results, "baseline": base, "reference": reference}


def load_case(replay: str) -> Dict:
    set_name, case_id = replay.split(":")
    return next(c for c in generate_cases(50, SETS[set_name]) if c["case_id"] == int(case_id))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-revision", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--replay", default=None, help="conjunto:caso, p. ej. test4:7 u orig:32")
    parser.add_argument("--with-d3", action="store_true", help="agrega el sistema del D3 al mismo estado")
    parser.add_argument("--dtype", default=None)
    args = parser.parse_args()

    from d4.llm import AdapterModel
    llm = AdapterModel(args.model, args.adapter, adapter_revision=args.adapter_revision,
                       dtype=args.dtype, prefix_cache=True)
    if args.replay:
        case = load_case(args.replay)
        tag = args.replay.replace(":", "")
        show(llm, case, tag, f"CASO {args.replay} ({case['difficulty']})", args.with_d3)
    else:
        seed = int(time.time() * 1000) % 1_000_000 if args.seed is None else args.seed
        show(llm, fresh_case(seed), f"seed{seed}",
             f"ESTADO NUEVO  |  semilla {seed}  |  (python -m d4.demo --seed {seed})", args.with_d3)


if __name__ == "__main__":
    main()
