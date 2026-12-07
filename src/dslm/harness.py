"""M2: one evaluation harness for every model (docs/DSLM_DECISION_LOG.md D-21..D-28).

Every model gets the same prompt (compact schema + CONVENTIONS + optional k retrieved TRAIN_v2 examples + question),
greedy decoding and the same output limit; every prediction is scored the same way:

    parse_ok    sqlglot parses it (SQLite dialect)
    exec_ok     the read-only executor runs it without error / refusal / timeout
    valid       parse_ok and exec_ok                      -> SQL validity
    correct     execution accuracy (EX) vs the gold result -> EX
    failure     not valid (no SQL, parse error, execution error, refusal, timeout)

Per-run: EX / validity / failure rate with item-clustered CIs, per split, language and difficulty; latency p50/p95
(generation only, after warm-up); output tokens per second; peak RAM / VRAM; generation seconds per correct answer.
Backends: hf (Transformers: fp32/fp16/bf16/8bit/4bit, optional LoRA adapter, cuda or cpu), ollama, and two
self-test backends (oracle = gold SQL, null = no SQL) that must score 100% and 0%.
"""
from __future__ import annotations

import json
import re
import platform
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from src.baselines.llm import CONVENTIONS, SYSTEM, compact_schema_prompt, extract_sql
from src.dslm.stats import cluster_ci
from src.evaluation.execution import execution_match
from src.utils.safe_sql import connect_ro

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data/benchmark/v2"
RUNS = ROOT / "experiments/dslm/runs"
E5 = "intfloat/multilingual-e5-small"     # base model: the fine-tuned linker saw held-out structures in v1 TRAIN
SEED, MAX_NEW_TOKENS, WARMUP = 0, 512, 3


def load_split(name: str) -> list[dict]:
    return [json.loads(l) for l in open(V2 / f"{name}.jsonl", encoding="utf-8")]


# ----------------------------------------------------------------------------------------------------------- prompt
class Retriever:
    """k most similar TRAIN_v2 questions by base multilingual-e5-small cosine (mean pooling, L2-normalised)."""

    def __init__(self, train: list[dict]):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.train = torch, train
        self.tok = AutoTokenizer.from_pretrained(E5)
        self.model = AutoModel.from_pretrained(E5).eval()
        self.E = self.embed([r["question"] for r in train])

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 64):
            b = self.tok([f"query: {t}" for t in texts[i:i + 64]], padding=True, truncation=True, max_length=256,
                         return_tensors="pt")
            with self.torch.no_grad():
                h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(self.torch.nn.functional.normalize(v, dim=-1).numpy())
        return np.concatenate(out)

    def examples(self, question: str, k: int) -> str:
        idx = np.argsort(-(self.E @ self.embed([question])[0]))[:k]
        return "\n\n".join(f"Question: {self.train[i]['question']}\nSQL:\n```sql\n{self.train[i]['sql']}\n```"
                           for i in idx[::-1])          # most similar last, next to the question


class PromptBuilder:
    """style "standard": schema + conventions (+ k examples) + question (every comparison uses this).
    style "qonly": the question alone, for probing models whose context window cannot hold the schema (D-33)."""

    def __init__(self, con, shots: int, train: list[dict], style: str = "standard"):
        schema = json.loads((ROOT / "data/schema/schema.json").read_text(encoding="utf-8"))
        self.head = "" if style == "qonly" else f"SCHEMA:\n{compact_schema_prompt(schema, con)}\n\n{CONVENTIONS}\n\n"
        self.shots = shots
        self.retriever = Retriever(train) if shots else None

    def messages(self, question: str) -> list[dict]:
        p = self.head
        if self.shots:
            p += f"EXAMPLES:\n{self.retriever.examples(question, self.shots)}\n\n"
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p + f"Question: {question}\nSQL:"}]


# --------------------------------------------------------------------------------------------------------- backends
@dataclass
class Gen:
    text: str
    latency_s: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    extra: dict = field(default_factory=dict)


class OracleBackend:
    """Self-test: returns the gold SQL. The harness must score it 100% EX and 100% validity."""
    name = "oracle"

    current: str | None = None          # set by evaluate() to the gold SQL of the question being asked

    def generate(self, messages):
        return Gen(f"```sql\n{self.current}\n```", 0.0)

    def memory(self):
        return {}


class NullBackend:
    """Self-test: returns no SQL. The harness must score it 0% EX and 100% failure."""
    name = "null"

    def generate(self, messages):
        return Gen("I cannot answer that.", 0.0)

    def memory(self):
        return {}


class HFBackend:
    def __init__(self, model: str, quant: str = "bf16", device: str = "cuda", adapter: str | None = None,
                 max_new_tokens: int = MAX_NEW_TOKENS):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.device, self.max_new = torch, device, max_new_tokens
        self.name = model
        torch.manual_seed(SEED)
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {"device_map": {"": 0} if device == "cuda" else {"": "cpu"}}
        if quant == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        elif quant == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kw["dtype"] = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[quant]
        t0 = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        # Pure greedy for every model: drop model-specific sampling / repetition penalties / n-gram blocking from
        # generation_config.json (e.g. Indus ships no_repeat_ngram_size=3, which would forbid repeated "JOIN ... ON").
        from transformers import GenerationConfig
        g = self.model.generation_config
        self.model.generation_config = GenerationConfig(bos_token_id=g.bos_token_id, eos_token_id=g.eos_token_id or self.tok.eos_token_id,
                                                        pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        c = self.model.config
        self.ctx = getattr(c, "max_position_embeddings", None) or getattr(c, "n_positions", None) or 10 ** 9
        self.fold_system = None                  # decided on the first prompt: does the chat template keep the system turn?
        self.load_s = round(time.perf_counter() - t0, 1)
        self.weights_mib = round(self.model.get_memory_footprint() / 2 ** 20)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def render(self, messages) -> str:
        def apply(m):
            try:      # Qwen3-style templates: no reasoning trace; other templates ignore the flag
                return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        sys_msg = messages[0]["content"] if messages[0]["role"] == "system" else None
        if self.fold_system is None:
            self.fold_system = bool(sys_msg) and sys_msg[:60] not in apply(messages)
        if self.fold_system:  # template drops the system turn (e.g. Indus): put the instructions in the user turn
            messages = [{"role": "user", "content": sys_msg + chr(10) * 2 + messages[1]["content"]}, *messages[2:]]
        return apply(messages)

    def generate(self, messages):
        torch = self.torch
        prompt = self.render(messages)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n_in = ids["input_ids"].shape[1]
        if n_in >= self.ctx - 16:                # never truncate silently: the prompt does not fit the context window
            return Gen("", 0.0, n_in, 0, {"context_overflow": True})
        if self.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=min(self.max_new, self.ctx - n_in), do_sample=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0, n_in:]
        return Gen(self.tok.decode(new, skip_special_tokens=True), dt, n_in, int(new.shape[0]),
                   {"hit_max_tokens": int(new.shape[0]) >= self.max_new})

    def prompt_ids(self, messages) -> list[int]:
        return self.tok(self.render(messages), add_special_tokens=False)["input_ids"]

    def set_prefix(self, ids: list[int] | None):
        """Shared-prefix KV cache (D-52): run the prefix common to every prompt once and keep its key/value cache.
        Batches then copy it instead of re-reading ~1,700 identical tokens per question."""
        self.prefix_ids, self.prefix_cache = ids, None
        if ids:
            with self.torch.inference_mode():
                self.prefix_cache = self.model(input_ids=self.torch.tensor([ids], device=self.model.device),
                                               use_cache=True).past_key_values

    def _gen_rows(self, rows: list[list[int]]) -> tuple[list[list[int]], float]:
        """Greedy generation for token-id prompts. Returns each row's new tokens (cut at end-of-turn) and seconds.
        Shared-prefix path: [prefix][pad...][suffix]; the attention mask hides the pads and position ids follow the
        mask, so each row sees exactly the tokens of its own unpadded prompt. Otherwise: ordinary left padding."""
        torch, dev = self.torch, self.model.device
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        P = len(self.prefix_ids) if getattr(self, "prefix_cache", None) is not None else 0
        kw = {}
        if P and all(r[:P] == self.prefix_ids for r in rows):
            import copy
            sfx = [r[P:] for r in rows]
            m = max(map(len, sfx))
            ids = [self.prefix_ids + [pad] * (m - len(s)) + s for s in sfx]
            att = [[1] * P + [0] * (m - len(s)) + [1] * len(s) for s in sfx]
            cache = copy.deepcopy(self.prefix_cache)
            cache.batch_repeat_interleave(len(rows))
            kw["cache"] = cache
        else:
            w = max(map(len, rows))
            ids = [[pad] * (w - len(r)) + r for r in rows]
            att = [[0] * (w - len(r)) + [1] * len(r) for r in rows]
        width = len(ids[0])
        sync = torch.cuda.synchronize if self.device == "cuda" else (lambda: None)
        sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(input_ids=torch.tensor(ids, device=dev), attention_mask=torch.tensor(att, device=dev),
                                      max_new_tokens=min(self.max_new, self.ctx - width), do_sample=False, **kw)
        sync()
        dt = time.perf_counter() - t0
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) | {pad}
        new = [row[:next((i for i, t in enumerate(row) if t in eos), len(row))] for row in out[:, width:].tolist()]
        return new, dt

    def generate_batch(self, batch: list[list[dict]]) -> list[Gen]:
        """Greedy generation for several prompts at once. Latency per question = batch time / size, i.e. throughput,
        not single-request latency (D-39)."""
        rows = [self.prompt_ids(m) for m in batch]
        if max(map(len, rows)) >= self.ctx - 16:
            return [self.generate(m) for m in batch]      # rare: fall back so overflow is handled per prompt
        new, dt = self._gen_rows(rows)
        return [Gen(self.tok.decode(n, skip_special_tokens=True), dt / len(batch), len(r), len(n),
                    {"hit_max_tokens": len(n) >= self.max_new, "batch": len(batch)}) for r, n in zip(rows, new)]

    def memory(self):
        import psutil
        m = {"weights_mib": self.weights_mib, "load_s": self.load_s,
             "peak_ram_mib": round(getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2 ** 20) or None}
        if self.device == "cuda":
            m["peak_vram_mib"] = round(self.torch.cuda.max_memory_allocated() / 2 ** 20)
        return m


class OllamaBackend:
    """Local GGUF serving through Ollama; no response cache (latency must be real)."""
    URL = "http://127.0.0.1:11434/api/chat"

    def __init__(self, model: str, num_ctx: int = 8192, max_new_tokens: int = MAX_NEW_TOKENS):
        self.name = model
        self.options = {"temperature": 0.0, "seed": SEED, "num_ctx": num_ctx, "num_predict": max_new_tokens}

    def generate(self, messages):
        body = {"model": self.name, "messages": messages, "stream": False, "options": self.options, "think": False}
        req = urllib.request.Request(self.URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900) as r:
            d = json.load(r)
        dt = time.perf_counter() - t0
        return Gen(d["message"]["content"], dt, d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                   {"hit_max_tokens": d.get("done_reason") == "length"})

    def memory(self):
        import psutil
        rss = sum(p.info["memory_info"].rss for p in psutil.process_iter(["name", "memory_info"])
                  if p.info["name"] and p.info["name"].lower().startswith(("ollama", "llama")))
        return {"server_ram_mib": round(rss / 2 ** 20), "gpu_used_mib_total": _gpu_used()}


# ------------------------------------------------------------------------------------------------------- evaluation
def get_sql(text: str) -> str | None:
    """Fenced ```sql block if present; otherwise the text from the first SELECT/WITH keyword; otherwise no SQL.
    Same rule for every model, so a chatty model is neither rewarded nor punished for prose around its query."""
    if "```" in text:
        return extract_sql(text)
    m = re.search(r"\b(WITH|SELECT)\b", text, re.I)
    return extract_sql(text[m.start():]) if m else None


def score(con, pred_sql: str | None, gold: dict) -> dict:
    import sqlglot
    if not pred_sql:
        return {"parse_ok": False, "exec_ok": False, "valid": False, "correct": False, "failure": "no_sql"}
    try:
        parse_ok = sqlglot.parse_one(pred_sql, read="sqlite") is not None
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError):
        parse_ok = False
    ex = execution_match(con, pred_sql, gold["sql"], gold["gold_result"])
    exec_ok = ex.error is None
    failure = None
    if not exec_ok:
        e = ex.error.lower()
        failure = "refused" if e.startswith("refused") else "timeout" if "interrupt" in e else "exec_error"
    elif not parse_ok:
        failure = "parse_error"        # SQLite ran it but sqlglot could not parse it: counted invalid, flagged
    return {"parse_ok": parse_ok, "exec_ok": exec_ok, "valid": parse_ok and exec_ok, "correct": bool(ex.correct),
            "failure": failure, "error": ex.error}


def evaluate(backend, splits: list[str], shots: int = 0, limit: int | None = None, out: Path | None = None,
             config: dict | None = None, style: str = "standard", batch: int = 1, bucket: bool = False,
             prefix_cache: bool = False) -> dict:
    con = connect_ro(ROOT / "data/processed/ingres.db")
    train = load_split("train")
    pb = PromptBuilder(con, shots, train, style)
    for r in train[:WARMUP]:                     # warm-up on TRAIN questions, never measured
        if isinstance(backend, OracleBackend):
            break
        backend.generate(pb.messages(r["question"]))
    done = {}
    if out and out.exists():                     # resume an interrupted run
        done = {json.loads(l)["id"]: json.loads(l) for l in open(out, encoding="utf-8")}
    rows, order = [], []
    for split in splits:
        data = load_split(split)[:limit] if limit else load_split(split)
        order += [g["id"] for g in data]
        rows += [done[g["id"]] for g in data if g["id"] in done]
        todo = [g for g in data if g["id"] not in done]
        if todo and (bucket or prefix_cache) and hasattr(backend, "prompt_ids"):
            ids = {g["id"]: backend.prompt_ids(pb.messages(g["question"])) for g in todo}
            if prefix_cache:                     # D-52: identical system + schema + conventions tokens, computed once
                from src.dslm.train import common_prefix_len
                first = next(iter(ids.values()))
                backend.set_prefix(first[:common_prefix_len(list(ids.values()))])
            if bucket:                           # D-53: similar lengths together; stable, ids kept, order restored below
                todo.sort(key=lambda g: len(ids[g["id"]]))
        for b in range(0, len(todo), batch):
            chunk = todo[b:b + batch]
            if len(chunk) > 1 and hasattr(backend, "generate_batch"):
                gens = backend.generate_batch([pb.messages(g["question"]) for g in chunk])
            else:
                gens = []
                for g in chunk:
                    if isinstance(backend, OracleBackend):
                        backend.current = g["sql"]
                    gens.append(backend.generate(pb.messages(g["question"])))
            for g, gen in zip(chunk, gens):
                sql = get_sql(gen.text)
                row = {"id": g["id"], "item_id": g["item_id"], "split": split, "language": g["language"],
                       "difficulty": g["difficulty"], "intent": g["intent"], "pred_sql": sql,
                       "latency_s": round(gen.latency_s, 4), "prompt_tokens": gen.prompt_tokens,
                       "output_tokens": gen.output_tokens, **gen.extra, **score(con, sql, g)}
                if gen.extra.get("context_overflow"):
                    row["failure"] = "context_overflow"
                rows.append(row)
                if out:
                    with open(out, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pos = {i: k for k, i in enumerate(order)}
    rows.sort(key=lambda r: pos[r["id"]])            # original question order, however the batches were formed
    if out:                                          # rewrite once complete, so the file is in benchmark order too
        tmp = out.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(out)
    return summarise(rows, backend, shots, {**(config or {}), "batch": batch, "bucket": bucket,
                                            "prefix_cache": prefix_cache})


def _pct(x: list[bool]) -> float:
    return round(100 * sum(x) / len(x), 1) if x else None


def _block(rows: list[dict]) -> dict:
    item_of = {r["id"]: r["item_id"] for r in rows}
    c = {r["id"]: int(r["correct"]) for r in rows}
    lo, hi = cluster_ci(c, item_of) if rows else (None, None)
    fails = {}
    for r in rows:
        if r["failure"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    return {"n": len(rows), "items": len(set(item_of.values())), "ex": _pct([r["correct"] for r in rows]),
            "ex_ci_cluster": [round(100 * lo, 1), round(100 * hi, 1)] if rows else None,
            "validity": _pct([r["valid"] for r in rows]), "failure_rate": _pct([bool(r["failure"]) for r in rows]),
            "failures": fails}


def summarise(rows: list[dict], backend, shots: int, config: dict) -> dict:
    lat = np.array([r["latency_s"] for r in rows if not r.get("context_overflow")])   # overflow rows never ran
    gen_s, out_tok = float(lat.sum()), sum(r["output_tokens"] for r in rows)
    n_correct = sum(r["correct"] for r in rows)
    res = {"config": {**config, "backend": type(backend).__name__, "model": backend.name, "shots": shots,
                      "max_new_tokens": MAX_NEW_TOKENS, "decoding": "greedy", "seed": SEED, "retriever": E5 if shots else None},
           "env": environment(), "overall": _block(rows),
           "by_split": {s: _block([r for r in rows if r["split"] == s]) for s in sorted({r["split"] for r in rows})},
           "by_split_language": {}, "by_split_difficulty": {},
           "speed": {"latency_kind": ("single_request" if config.get("batch", 1) == 1 or not hasattr(backend, "generate_batch")
                                      else "batched_throughput_per_question"),   # never compare the two (D-39)
                     "latency_p50_s": round(float(np.percentile(lat, 50)), 3) if len(lat) else None,
                     "latency_p95_s": round(float(np.percentile(lat, 95)), 3) if len(lat) else None,
                     "output_tokens_per_s": round(out_tok / gen_s, 1) if gen_s else None,
                     "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rows])), 1) if rows else None,
                     "hit_max_tokens": sum(bool(r.get("hit_max_tokens")) for r in rows),
                     "context_overflow": sum(bool(r.get("context_overflow")) for r in rows),
                     "generation_s_per_correct": round(gen_s / n_correct, 3) if n_correct else None},
           "memory": backend.memory()}
    for s in res["by_split"]:
        sub = [r for r in rows if r["split"] == s]
        res["by_split_language"][s] = {l: _block([r for r in sub if r["language"] == l]) for l in sorted({r["language"] for r in sub})}
        res["by_split_difficulty"][s] = {d: _block([r for r in sub if r["difficulty"] == d]) for d in sorted({r["difficulty"] for r in sub})}
    return res


# ------------------------------------------------------------------------------------------------------ environment
def _gpu_used():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=10).stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    def v(p):
        try:
            return version(p)
        except PackageNotFoundError:
            return None
    env = {"python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
           "packages": {p: v(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "sqlglot")},
           "gpu_used_mib_at_end": _gpu_used()}
    try:
        env["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                           cwd=ROOT, timeout=10).stdout.strip()
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        env["gpu"] = q or None
    except (OSError, subprocess.SubprocessError):
        pass
    return env
