"""
fill_d4.py -- escribe report/d4_numbers.tex a partir de los archivos del D4.

Fuentes (todas en el repositorio):
    results_d4/summary.json        exactitud, tests pareados, diagnostico, fallos   (python -m d4.report)
    results_d4/facts.json          el Analista solo, 196 pares, base vs ajustado
    d4/training/train_log.json     configuracion, hardware, tiempo y curvas de perdida
    d4/data/stats.json             tamano y etiquetas del dataset
    d4/data/hand_check_sample.csv  revision a mano

    python report/fill_d4.py                 # despues de correr d4.evaluate / d4.report
    python report/fill_d4.py --placeholder   # plantilla con '??' (antes de tener resultados)

Luego:  cd report && pdflatex deliverable4_es.tex  (dos veces)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = {"direct": "Base", "notype": "Heur", "decomposed_words": "Stwo", "agents_full": "Full",
        "agents_memory": "Mem", "agents_ft": "Ft"}
GROUPS = {"orig": "O", "holdout": "H", "test4": "T", "all": "A"}
COMP = {("agents_ft", "agents_memory"): "Mem", ("agents_ft", "agents_full"): "Full",
        ("agents_ft", "decomposed_words"): "Stwo", ("agents_ft", "direct"): "Base", ("agents_ft", "notype"): "Heur"}
Q = "\\ph{??}"


def num(x, d=1) -> str:
    return "--" if x is None else f"{x:.{d}f}".replace(".", "{,}")


def pval(p) -> str:
    if p is None:
        return "--"
    if p >= 0.001:
        return num(p, 3)
    exp = math.floor(math.log10(p))
    return f"{num(p / 10 ** exp, 1)}\\times10^{{{exp}}}"


def esc(s) -> str:
    return (str(s).replace("\\", "").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
            .replace("#", "\\#").replace("$", "").replace("{", "").replace("}", "").replace("~", ""))


def macros(results: Path = ROOT / "results_d4", train_log: Path = ROOT / "d4" / "training" / "train_log.json") -> dict:
    summary = json.loads((Path(results) / "summary.json").read_text(encoding="utf-8"))
    log = json.loads(Path(train_log).read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "d4" / "data" / "stats.json").read_text(encoding="utf-8"))
    m = {}
    for g, gk in GROUPS.items():
        table = summary["tables"].get(g, {})
        for s, sk in KEYS.items():
            t = table.get(s)
            m[f"acc{sk}{gk}"] = num(t["acc_pct"]) if t else "--"
            m[f"ci{sk}{gk}"] = f"{t['acc_ci95'][0]:.0f}--{t['acc_ci95'][1]:.0f}" if t else "--"
    for s, sk in KEYS.items():
        t = summary["tables"]["all"].get(s)
        m[f"calls{sk}"] = num(t["llm_calls_per_state"]) if t else "--"
        m[f"secs{sk}"] = num(t["seconds_per_state"], 2) if t else "--"
    for g, gk in (("all", "A"), ("test4", "T")):
        for c in summary["comparisons"].get(g, []):
            k = COMP.get((c["a"], c["b"]))
            if k:
                m[f"win{k}{gk}"] = str(c["a_right_b_wrong"])
                m[f"loss{k}{gk}"] = str(c["b_right_a_wrong"])
                m[f"p{k}{gk}"] = pval(c["p_value"])
    m["nAll"] = str(sum(v["n_states"] for v in summary["sets"].values()))

    f = summary["facts"]
    for k, mk in (("base", "Base"), ("finetuned", "Ft")):
        m[f"facts{mk}"] = str(f[k]["correct"])
        m[f"factsPct{mk}"] = num(f[k]["accuracy_pct"])
        for mult, tag in (("x2", "Two"), ("x1", "One"), ("x0.5", "Half"), ("x0", "Zero")):
            m[f"facts{mk}{tag}"] = f[k]["by_true_multiplier"].get(mult, "--")
        m[f"normalShare{mk}"] = num(100 * f[k]["answers"].get("normal damage", 0) / 196)
    m["factsAlwaysOne"] = num(summary["facts_always_normal_pct"])
    m["nWrongFt"] = str(len(f["finetuned"]["wrong"]))
    m["wrongFt"] = esc("; ".join(f["finetuned"]["wrong"][:4]) or "ninguno")

    a = summary["agents"]
    for s, sk in (("agents_full", "Full"), ("agents_memory", "Mem"), ("agents_ft", "Ft")):
        if s in a:
            m[f"factsRight{sk}"] = num(a[s]["facts_right_pct"])
            m[f"nPlanMissed{sk}"] = str(a[s]["states_plan_missed_a_move"])
            m[f"nDeviated{sk}"] = str(a[s]["states_final_differs_from_calculator"])
    m["nFacts"] = str(a["agents_ft"]["facts"])
    m["alwaysOneStates"] = num(a["agents_ft"]["always_x1_right_pct"])
    m["fixedFt"] = str(summary["fact_changes_vs_control"]["facts_fixed"])
    m["brokenFt"] = str(summary["fact_changes_vs_control"]["facts_broken"])

    fails = summary["failures_ft"]
    m["nFailFt"] = str(len(fails))
    m["nFailMem"] = str(summary["failures_control"])
    causes = {}
    for x in fails:
        causes[x["cause"]] = causes.get(x["cause"], 0) + 1
    m["failCauses"] = esc(", ".join(f"{v} {k}" for k, v in sorted(causes.items(), key=lambda kv: -kv[1])) or "ninguno")
    if fails:
        fc = fails[0]
        m.update({"fcId": esc(fc["case_id"]), "fcDiff": esc(fc["difficulty"]), "fcChosen": esc(fc["chosen"]),
                  "fcRef": esc(fc["reference"]), "fcRegret": num(100 * (fc["regret"] or 0), 0),
                  "fcCause": esc(fc["cause"])})

    hp = log["hyperparameters"]
    tail = [s["loss"] for s in log["steps"][-max(1, len(log["steps"]) // hp["epochs"]):]]
    m.update({
        "nTrain": str(stats["train"]["examples"]), "nVal": str(stats["val"]["examples"]),
        "nTrainTpl": str(stats["templates"]["train"]), "nValTpl": str(stats["templates"]["val"]),
        "nSE": str(stats["train"]["labels"].get("super effective", 0)),
        "nND": str(stats["train"]["labels"].get("normal damage", 0)),
        "nNVE": str(stats["train"]["labels"].get("not very effective", 0)),
        "nNE": str(stats["train"]["labels"].get("no effect", 0)),
        "epochs": str(hp["epochs"]), "lr": f"{hp['lr']:.0e}".replace("e-0", "\\times10^{-") + "}",
        "batch": str(hp["batch"]), "loraR": str(hp["r"]), "loraAlpha": str(hp["alpha"]),
        "loraDrop": num(hp["dropout"], 2), "seed": str(hp["seed"]),
        "steps": str(log["steps"][-1]["step"]), "trainMin": num(log["train_seconds"] / 60),
        "gpu": esc(log["hardware"]["gpu"]), "libs": esc(f"torch {log['hardware']['torch'].split('+')[0]}, "
                                                        f"transformers {log['hardware']['transformers']}, "
                                                        f"peft {log['hardware']['peft']}"),
        "nTrainable": num(log["trainable_params"] / 1e6), "pctTrainable": num(100 * log["trainable_params"] / log["total_params"], 2),
        "lossStart": num(log["steps"][0]["loss"], 2), "lossEnd": num(sum(tail) / len(tail), 4),
        "valStart": num(log["evals"][0]["val_loss"], 2), "valEnd": num(log["evals"][-1]["val_loss"], 4),
        "valAccStart": num(100 * log["epochs"][0]["val_accuracy"]), "valAccEnd": num(100 * log["epochs"][-1]["val_accuracy"]),
        "hfRepo": esc(log.get("hub", {}).get("repo", "??")),
        "hfCommit": esc(str(log.get("hub", {}).get("commit", "??"))[:10]),
    })
    sample = ROOT / "d4" / "data" / "hand_check_sample.csv"
    rows = list(csv.DictReader(sample.open(encoding="utf-8")))
    checked = [r for r in rows if r["agrees"] in ("yes", "no")]
    m["nHand"] = str(len(rows))
    m["nHandChecked"] = str(len(checked))
    m["nHandAgree"] = str(sum(r["agrees"] == "yes" for r in checked)) if checked else "\ph{pendiente}"
    return m


def write(values: dict, placeholder: bool) -> Path:
    out = ROOT / "report" / "d4_numbers.tex"
    lines = ["% generado por report/fill_d4.py -- no editar a mano"]
    for k, v in sorted(values.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{Q if placeholder else v}}}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--placeholder", action="store_true")
    ap.add_argument("--results", default=str(ROOT / "results_d4"))
    ap.add_argument("--train-log", default=str(ROOT / "d4" / "training" / "train_log.json"))
    args = ap.parse_args()
    print(write(macros(args.results, args.train_log), args.placeholder))
