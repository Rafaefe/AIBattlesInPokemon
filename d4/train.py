"""
train.py -- ajuste fino LoRA del Analista de tipos (Deliverable 4).

    python -m d4.data                                         # dataset (ya versionado en d4/data/)
    python -m d4.train                                        # entrena -> d4/adapter/ (no se versiona)
    python -m d4.train --push <usuario>/<repo>                # ademas lo publica en Hugging Face

Metodo: LoRA sobre TODAS las proyecciones lineales de Qwen2.5-1.5B-Instruct (atencion y MLP),
pesos base congelados en fp32. Perdida = entropia cruzada SOLO sobre los tokens de la
respuesta del asistente (la frase + <|im_end|>): exactamente lo que puntua choose() al
evaluar. Bucle de entrenamiento propio (PyTorch), sin Trainer, para registrar cada paso.

Salidas (en --out y copiadas a d4/training/ para el repositorio):
    train_log.json   configuracion, hardware, tiempo, perdida por paso, perdida de validacion
                     y exactitud por epoca en las plantillas de validacion
    loss_curve.png   curva de perdida (entrenamiento y validacion)
    adapter_*        el adaptador (solo en --out y en Hugging Face)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = Path(__file__).resolve().parent / "data"
LOG_DIR = Path(__file__).resolve().parent / "training"
PHRASES = ["super effective", "normal damage", "not very effective", "no effect"]
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(tokenizer, messages: List[Dict], end_ids: set) -> Dict:
    """ids del chat completo y etiquetas: -100 en el prompt; la respuesta hasta <|im_end|> inclusive."""
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "the chat template changed the prompt prefix"
    end = next((j + 1 for j in range(len(p_ids), len(f_ids)) if f_ids[j] in end_ids), len(f_ids))
    ids = f_ids[:end]
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + ids[len(p_ids):]}


def collate(batch: List[Dict], pad_id: int, torch):
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        mask[i, :n] = 1
    return ids, labels, mask


def answer_logprobs(model, batch: List[Dict], pad_id: int, torch, device):
    """
    log P de cada token de la respuesta, por secuencia. El log-softmax se calcula SOLO en las
    posiciones de la respuesta (unas pocas por secuencia), no sobre las ~100 x 152k del vocabulario:
    asi la evaluacion cabe en la T4 junto al modelo en fp32.
    """
    ids, labels, mask = (t.to(device) for t in collate(batch, pad_id, torch))
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
    target = labels[:, 1:]
    rows, cols = (target != -100).nonzero(as_tuple=True)
    logp = torch.log_softmax(logits[rows, cols].float(), -1).gather(1, target[rows, cols][:, None])[:, 0]
    per_seq = torch.zeros(len(batch), device=device).index_add_(0, rows, logp)
    return per_seq, len(rows)


def mean_loss(model, examples: List[Dict], pad_id: int, torch, device, batch_size: int = 8) -> float:
    model.eval()
    total, tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            per_seq, n = answer_logprobs(model, examples[i:i + batch_size], pad_id, torch, device)
            total -= per_seq.sum().item()
            tokens += n
    model.train()
    return total / tokens


def choice_accuracy(model, tokenizer, rows: List[Dict], end_ids: set, pad_id: int, torch, device,
                    batch_size: int = 8) -> float:
    """Exactitud con la misma regla que d2.llm.choose(): gana la frase con mayor log P(frase + fin)."""
    model.eval()
    seqs = []
    for r in rows:
        for phrase in PHRASES:
            seqs.append(encode(tokenizer, r["messages"][:-1] + [{"role": "assistant", "content": phrase}], end_ids))
    scores = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            per_seq, _ = answer_logprobs(model, seqs[i:i + batch_size], pad_id, torch, device)
            scores += per_seq.tolist()
    model.train()
    right = 0
    for k, r in enumerate(rows):
        best = max(range(4), key=lambda j: scores[4 * k + j])
        right += PHRASES[best] == r["messages"][-1]["content"]
    return right / len(rows)


def plot(log: Dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [s["step"] for s in log["steps"]]
    loss = [s["loss"] for s in log["steps"]]
    window = max(1, len(loss) // 40)
    smooth = [sum(loss[max(0, i - window + 1):i + 1]) / len(loss[max(0, i - window + 1):i + 1])
              for i in range(len(loss))]
    fig, ax = plt.subplots(figsize=(4.2, 2.4), dpi=200)
    ax.plot(steps, loss, color="#9db4d6", linewidth=0.6, label="train (step)")
    ax.plot(steps, smooth, color="#1f4e8c", linewidth=1.4, label=f"train (avg {window})")
    ax.plot([e["step"] for e in log["evals"]], [e["val_loss"] for e in log["evals"]],
            "o-", color="#c2410c", markersize=2.5, linewidth=1.2, label="validation")
    for e in log["epochs"][:-1]:
        ax.axvline(e["step"], color="#999999", linewidth=0.5, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (answer tokens)")
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=6)
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


MODEL_CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
language: [en]
tags: [lora, pokemon, type-chart, agents]
---

# Gen I Type Analyst — LoRA adapter for {base}

Adapter for the **Type Analyst** agent of the multi-agent system in
<https://github.com/Rafaefe/AIBattlesInPokemon> (Generative AI 580694, Universidad de Concepción,
Deliverable 4). Given one attacking type and one defending type, the agent answers with the
Generation I (Pokémon Red/Blue) phrase: `super effective`, `normal damage`, `not very effective`
or `no effect`. The other agents of the system keep the base model.

- **Data:** the 14×14 = 196 type pairs × 10 question templates = {n_train} training examples
  ({n_val} validation examples with 2 held-out templates). Labels come from the Gen I type chart
  (deterministic rule), not from another model. The exact question used at evaluation time is
  not among the templates.
- **Method:** LoRA r={r}, alpha={alpha}, dropout={dropout}, on {modules}; {epochs} epochs,
  lr {lr} (warmup {warmup:.0%} + cosine), batch {batch}, AdamW, fp32, seed {seed}.
  Loss only on the answer tokens.
- **Hardware / time:** {hardware}, {minutes:.1f} min.
- **Final losses:** train {train_loss:.4f}, validation {val_loss:.4f}; validation accuracy {val_acc:.1%}.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("{base}")
model = PeftModel.from_pretrained(base, "{repo}")
```

In the repository: `python -m d4.evaluate --adapter {repo}` reproduces the reported results.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=str(DATA_DIR))
    parser.add_argument("--out", default="d4/adapter")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--micro-batch", type=int, default=4, help="acumulacion de gradiente (memoria de la T4)")
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--max-steps", type=int, default=None, help="solo para pruebas rapidas")
    parser.add_argument("--push", default=None, help="repo de Hugging Face, p. ej. usuario/gen1-type-analyst-lora")
    args = parser.parse_args()

    import torch
    import transformers
    import peft
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.model, **{dtype_kw: torch.float32})
    model.to(device)
    revision = getattr(model.config, "_commit_hash", None)
    lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                      target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[train] {args.model} @ {revision} | {device} {gpu} | LoRA {trainable / 1e6:.1f}M / {total / 1e9:.2f}B params")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    vocab = tokenizer.get_vocab()
    end_ids = {vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab}
    train_rows, val_rows = read_jsonl(Path(args.data) / "train.jsonl"), read_jsonl(Path(args.data) / "val.jsonl")
    train = [encode(tokenizer, r["messages"], end_ids) for r in train_rows]
    val = [encode(tokenizer, r["messages"], end_ids) for r in val_rows]

    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    warmup = max(1, int(args.warmup * total_steps))
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    log = {"model": args.model, "model_revision": revision, "method": "LoRA", "target_modules": TARGET_MODULES,
           "hyperparameters": {k: getattr(args, k) for k in ("epochs", "lr", "batch", "micro_batch", "r", "alpha", "dropout",
                                                              "warmup", "seed", "max_steps")},
           "optimizer": "AdamW (weight_decay 0), linear warmup + cosine decay", "precision": "fp32",
           "loss": "cross-entropy on assistant answer tokens (+ <|im_end|>) only",
           "trainable_params": trainable, "total_params": total,
           "data": {"train_examples": len(train), "val_examples": len(val), "dir": "d4/data"},
           "hardware": {"device": device, "gpu": gpu, "torch": torch.__version__,
                        "transformers": transformers.__version__, "peft": peft.__version__},
           "steps": [], "evals": [], "epochs": []}

    log["evals"].append({"step": 0, "val_loss": round(mean_loss(model, val, pad_id, torch, device), 5)})
    acc0 = choice_accuracy(model, tokenizer, val_rows, end_ids, pad_id, torch, device)
    log["epochs"].append({"epoch": 0, "step": 0, "val_accuracy": round(acc0, 4)})
    print(f"[train] paso 0: val_loss {log['evals'][0]['val_loss']:.4f} | val_acc {acc0:.3f}")

    model.train()
    started, step = time.time(), 0
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            if step >= total_steps:
                break
            batch = [train[j] for j in order[i:i + args.batch]]
            n_tokens = sum(sum(l != -100 for l in b["labels"][1:]) for b in batch)
            loss_sum = 0.0
            # micro-batches con acumulacion: mismo gradiente que el batch completo (media por token)
            for k in range(0, len(batch), args.micro_batch):
                per_seq, _ = answer_logprobs(model, batch[k:k + args.micro_batch], pad_id, torch, device)
                micro = -per_seq.sum() / n_tokens
                micro.backward()
                loss_sum += micro.item()
            loss = torch.tensor(loss_sum)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            log["steps"].append({"step": step, "epoch": epoch, "loss": round(loss.item(), 5),
                                 "lr": round(sched.get_last_lr()[0], 8)})
            if step % args.eval_every == 0 or step == total_steps:
                v = mean_loss(model, val, pad_id, torch, device)
                log["evals"].append({"step": step, "val_loss": round(v, 5)})
                print(f"[train] paso {step}/{total_steps} | epoca {epoch} | loss {loss.item():.4f} | "
                      f"val_loss {v:.4f} | {time.time() - started:.0f}s")
        acc = choice_accuracy(model, tokenizer, val_rows, end_ids, pad_id, torch, device)
        log["epochs"].append({"epoch": epoch, "step": step, "val_accuracy": round(acc, 4)})
        print(f"[train] fin de epoca {epoch}: exactitud en validacion {acc:.3f}")
        if step >= total_steps:
            break
    log["train_seconds"] = round(time.time() - started, 1)
    log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tail = log["steps"][-steps_per_epoch:]
    card = MODEL_CARD.format(base=args.model, repo=args.push or str(out), n_train=len(train), n_val=len(val),
                             r=args.r, alpha=args.alpha, dropout=args.dropout, modules=", ".join(TARGET_MODULES),
                             epochs=args.epochs, lr=args.lr, warmup=args.warmup, batch=args.batch, seed=args.seed,
                             hardware=gpu, minutes=log["train_seconds"] / 60,
                             train_loss=sum(s["loss"] for s in tail) / len(tail),
                             val_loss=log["evals"][-1]["val_loss"], val_acc=log["epochs"][-1]["val_accuracy"])
    (out / "README.md").write_text(card, encoding="utf-8")
    (out / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    plot(log, out / "loss_curve.png")
    LOG_DIR.mkdir(exist_ok=True)
    for name in ("train_log.json", "loss_curve.png", "README.md"):
        shutil.copy(out / name, LOG_DIR / ("model_card.md" if name == "README.md" else name))
    print(f"[train] listo en {log['train_seconds'] / 60:.1f} min -> {out} (registro en {LOG_DIR})")

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, exist_ok=True)
        info = api.upload_folder(folder_path=str(out), repo_id=args.push,
                                 commit_message=f"Gen I Type Analyst LoRA ({args.epochs} epochs, seed {args.seed})")
        sha = getattr(info, "oid", None) or api.model_info(args.push).sha
        log["hub"] = {"repo": args.push, "url": f"https://huggingface.co/{args.push}", "commit": sha}
        for path in (out / "train_log.json", LOG_DIR / "train_log.json"):
            path.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"[train] publicado: https://huggingface.co/{args.push} (commit {sha})")


if __name__ == "__main__":
    main()
