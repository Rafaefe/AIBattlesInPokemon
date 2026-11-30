"""
llm.py -- un solo Qwen2.5-1.5B-Instruct en memoria con el adaptador LoRA del D4 encima.

    m = AdapterModel("Qwen/Qwen2.5-1.5B-Instruct", "<usuario>/<repo-del-adaptador>")
    m.generate(...) / m.choose(...)       -> modelo BASE (adaptador apagado)
    m.finetuned.generate(...) / .choose() -> modelo AJUSTADO (adaptador encendido)

Por defecto el adaptador esta APAGADO: el Coordinador, B0 y S2 corren con el modelo base
y solo el Analista de los sistemas "ft" recibe la vista `finetuned`. Cada modo tiene su
propio cache de respuestas, para que una respuesta del base nunca se reutilice como del
ajustado (ni al reves). Un solo modelo en la GPU: la T4 no tiene memoria para dos en fp32.
"""

from __future__ import annotations

from typing import Dict, Optional

from d2.llm import HFModel


class AdapterModel(HFModel):
    def __init__(self, model_id: str, adapter: str, adapter_revision: Optional[str] = None, **kw):
        super().__init__(model_id, **kw)
        from peft import PeftModel

        self.model = PeftModel.from_pretrained(self.model, adapter, revision=adapter_revision)
        self.model.to(self.device).eval()
        self.adapter = adapter
        self.adapter_revision = adapter_revision or _hub_sha(adapter)
        self._caches = {False: (self._gen_cache, self._choice_cache), True: ({}, {})}
        self.calls_ft = {"generate": 0, "choose": 0}
        self.finetuned = FineTunedView(self)
        if kw.get("verbose", True):
            print(f"[llm] adaptador {adapter} @ {self.adapter_revision}")

    def _run(self, on: bool, fn, *args, **kwargs):
        previous = (self._gen_cache, self._choice_cache)
        self._gen_cache, self._choice_cache = self._caches[on]
        try:
            if on:
                return fn(*args, **kwargs)
            with self.model.disable_adapter():
                return fn(*args, **kwargs)
        finally:
            self._gen_cache, self._choice_cache = previous

    # base (adaptador apagado): la interfaz de siempre
    def generate(self, *args, **kwargs):
        return self._run(False, HFModel.generate.__get__(self), *args, **kwargs)

    def choose(self, *args, **kwargs):
        return self._run(False, HFModel.choose.__get__(self), *args, **kwargs)

    # ajustado (adaptador encendido): solo a traves de self.finetuned
    def _generate_ft(self, *args, **kwargs):
        self.calls_ft["generate"] += 1
        return self._run(True, HFModel.generate.__get__(self), *args, **kwargs)

    def _choose_ft(self, *args, **kwargs):
        self.calls_ft["choose"] += 1
        return self._run(True, HFModel.choose.__get__(self), *args, **kwargs)

    def describe(self) -> Dict:
        return {**super().describe(), "adapter": self.adapter, "adapter_revision": self.adapter_revision,
                "calls_finetuned": dict(self.calls_ft)}


class FineTunedView:
    """Lo que recibe el Analista ajustado: misma interfaz que HFModel (generate / choose)."""

    def __init__(self, model: AdapterModel):
        self.model = model
        self.name = f"{model.model_id} + LoRA {model.adapter}"

    @property
    def calls(self):
        return self.model.calls_ft

    def generate(self, *args, **kwargs):
        return self.model._generate_ft(*args, **kwargs)

    def choose(self, *args, **kwargs):
        return self.model._choose_ft(*args, **kwargs)


def _hub_sha(adapter: str) -> Optional[str]:
    """Commit del adaptador en Hugging Face (None si es una carpeta local o no hay red)."""
    try:
        from pathlib import Path
        if Path(adapter).exists():
            return None
        from huggingface_hub import HfApi
        return HfApi().model_info(adapter).sha
    except Exception:                                    # pragma: no cover
        return None
