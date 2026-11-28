"""
Tests del Deliverable 4 con modelos FALSOS (sin GPU, sin peft, sin descargas): el dataset,
su separacion de la evaluacion y que solo el Analista use los pesos ajustados.

    python -m pytest -q tests
"""

from __future__ import annotations

import csv
import json

import pytest

from d2.ground_truth import single_effectiveness
from d2.states import generate_cases, public_view
from d3 import agents
from d3.prompting import load_prompt
from d4 import data, evaluate, report
from tests.test_d3 import FakeAgentLLM, _imports, ROOT

PHRASE = {2.0: "super effective", 1.0: "normal damage", 0.5: "not very effective", 0.0: "no effect"}


def _rows(split):
    path = data.DATA_DIR / f"{split}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ dataset --

def test_dataset_files_are_what_the_script_builds():
    """d4/data/*.jsonl versionados == lo que reconstruye `python -m d4.data`."""
    built = data.build()
    for split in ("train", "val"):
        assert _rows(split) == built[split]


def test_dataset_labels_are_the_gen1_chart_for_every_pair():
    for split, n_templates in (("train", len(data.TRAIN_TEMPLATES)), ("val", len(data.VAL_TEMPLATES))):
        rows = _rows(split)
        assert len(rows) == n_templates * 196
        for r in rows:
            assert r["messages"][-1]["content"] == PHRASE[single_effectiveness(r["attack"], r["defend"])]
        pairs = {(r["attack"], r["defend"]) for r in rows}
        assert len(pairs) == 196


def test_train_and_validation_use_different_wordings():
    train = {r["template"] for r in _rows("train")}
    val = {r["template"] for r in _rows("val")}
    assert train and val and not train & val
    assert not set(data.TRAIN_TEMPLATES) & set(data.VAL_TEMPLATES)


def test_eval_prompt_never_in_training():
    """La pregunta que el sistema le hace al Analista en la evaluacion no esta en los datos."""
    prompt = load_prompt("analyst", "v3")
    users = {r["messages"][1]["content"] for s in ("train", "val") for r in _rows(s)}
    for atk in data.TYPES:
        for dfn in data.TYPES:
            asked = prompt.render("answer_memory", attack=atk, defend=dfn, feedback="")
            assert asked not in users
            assert all(f"how effective is a {atk}-type attack against a {dfn}-type" not in u.lower() for u in users)
    assert all(not u.startswith("Question:") for u in users)


def test_training_data_contains_no_battle_state():
    """La unidad de evaluacion del sistema son estados: ninguno aparece en los datos."""
    for s in ("train", "val"):
        for r in _rows(s):
            text = r["messages"][1]["content"]
            assert "MOVE_" not in text and "HP" not in text and "PP" not in text and "power" not in text.lower()


def test_hand_check_sample_is_stratified_and_labelled_by_the_chart():
    with (data.DATA_DIR / "hand_check_sample.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == data.HAND_CHECK_N
    assert {r["dataset_label"] for r in rows} == set(PHRASE.values())
    for r in rows:
        assert r["dataset_label"] == PHRASE[single_effectiveness(r["attack"], r["defend"])]
        if r["checked_label"]:                       # lo que el equipo reviso a mano
            assert r["agrees"] in {"yes", "no"}


def test_new_d4_states_are_not_states_of_d1_to_d3():
    def key(c):
        return json.dumps([c["player_types"], c["enemy_types"], c["moves"]], sort_keys=True)
    old = {key(c) for s in ("orig", "holdout") for c in generate_cases(50, evaluate.SETS[s])}
    new = [key(c) for c in generate_cases(50, evaluate.SETS["test4"])]
    assert not old & set(new)


# ------------------------------------------------------------- el sistema --

class Recorder(FakeAgentLLM):
    def __init__(self, label, **kw):
        super().__init__(**kw)
        self.label, self.systems = label, []

    def generate(self, prompt, max_new_tokens=32, system=None):
        self.systems.append(system)
        return super().generate(prompt, max_new_tokens, system)

    def choose(self, prompt, options, system=None):
        self.systems.append(system)
        return super().choose(prompt, options, system)


class FakeAdapterModel(Recorder):
    """Como d4.llm.AdapterModel: el objeto es el modelo base; .finetuned es el ajustado."""

    def __init__(self, ft_facts=None):
        super().__init__("base")
        self.finetuned = Recorder("ft", facts=ft_facts)
        self.adapter, self.adapter_revision = "fake/adapter", None


def test_only_the_analyst_runs_on_the_finetuned_weights():
    llm = FakeAdapterModel()
    case = public_view(generate_cases(3, 1)[0])
    d = evaluate.decide(llm, "agents_ft", case)
    analyst = load_prompt("analyst", "v3").render("system")
    assert llm.finetuned.systems and all(s == analyst for s in llm.finetuned.systems)
    assert llm.systems and analyst not in llm.systems                   # el Coordinador usa el base
    assert d.trace["prompts"]["analyst"]["file"] == "d3/prompts/analyst.v3.md"
    assert all(f["decision"] == "ANSWER" and f["passage"] is None for f in d.trace["facts"])
    assert not any(m["from"] == "verifier" for m in d.trace["messages"])


def test_control_is_the_same_system_with_the_base_analyst():
    llm = FakeAdapterModel()
    case = public_view(generate_cases(3, 1)[0])
    ctrl = evaluate.decide(llm, "agents_memory", case)
    assert llm.finetuned.systems == [] and ctrl.trace["analyst_model"] == "base"   # el control no toca el ajustado
    ft = evaluate.decide(llm, "agents_ft", case)
    strip = lambda cfg: {k: v for k, v in cfg.items() if k not in ("name", "finetuned")}
    assert strip(ctrl.trace["config"]) == strip(ft.trace["config"])
    assert [m["kind"] for m in ctrl.trace["messages"]] == [m["kind"] for m in ft.trace["messages"]]


def test_finetuned_config_refuses_to_run_without_the_finetuned_analyst():
    with pytest.raises(ValueError):
        agents.run_agents(FakeAgentLLM(), public_view(generate_cases(3, 1)[0]), agents.CONFIGS["ft"])


def test_d3_systems_did_not_change():
    assert agents.CONFIGS["full"].analyst_prompt == "v2" and not agents.CONFIGS["full"].finetuned
    assert agents.PROMPT_VERSIONS == {"coordinator": "v2", "analyst": "v2", "verifier": "v2"}


def test_d4_runtime_never_sees_the_type_chart():
    """El modelo ajustado se carga sin tocar la tabla: d4/llm.py solo depende de d2.llm."""
    assert {m for m in _imports(ROOT / "d4" / "llm.py") if m.startswith(("d2", "d3", "d4"))} == {"d2.llm"}


def test_evaluation_and_report_end_to_end_with_fake_models(tmp_path):
    wrong = lambda a, d: 1.0                              # un "ajustado" que solo dice normal damage
    llm = FakeAdapterModel(ft_facts=wrong)
    for s in ("orig", "test4"):
        evaluate.run(llm, s, n=3, out=tmp_path, progress=False)
    text = report.build_report(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["tables"]["all"]["agents_memory"]["acc_pct"] == 100.0   # el falso base sabe la tabla
    assert summary["agents"]["agents_ft"]["facts_right_pct"] == summary["agents"]["agents_ft"]["always_x1_right_pct"]
    assert summary["fact_changes_vs_control"]["facts_fixed"] == 0
    assert (tmp_path / "test4" / "traces" / "agents_ft.jsonl").exists()
    assert "Resultados Deliverable 4" in text
