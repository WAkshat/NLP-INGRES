"""M3 tokenizer inspection: does each candidate model's tokenizer fit the task?

Per tokenizer: vocabulary size, context window, rendered prompt length (zero-shot and k=3, with the model's own chat
template), gold SQL length, fertility (tokens per word) and characters per token for each language, and whether
encode->decode is lossless (characters the vocabulary cannot represent are lost).

    .venv-dslm/Scripts/python scripts/dslm/m3_tokenizers.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dslm.harness import PromptBuilder, load_split  # noqa: E402
from src.utils.safe_sql import connect_ro  # noqa: E402

MODELS = ["makers-lab/Indus-1.1B-IT", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen/Qwen3-4B"]
train, dev = load_split("train"), load_split("dev")
con = connect_ro(ROOT / "data/processed/ingres.db")
pb0, pb3 = PromptBuilder(con, 0, train), PromptBuilder(con, 3, train)
msgs0 = [pb0.messages(r["question"]) for r in dev]
msgs3 = [pb3.messages(r["question"]) for r in dev]


def render(tok, m):
    def apply(x):
        try:
            return tok.apply_chat_template(x, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(x, tokenize=False, add_generation_prompt=True)
    if m[0]["content"][:60] not in apply(m):          # same system-folding rule as the harness
        m = [{"role": "user", "content": m[0]["content"] + "\n\n" + m[1]["content"]}]
    return apply(m)


res = {}
for name in MODELS:
    tok, cfg = AutoTokenizer.from_pretrained(name), AutoConfig.from_pretrained(name)
    ctx = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None)
    n = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    p0 = np.array([n(render(tok, m)) for m in msgs0])
    p3 = np.array([n(render(tok, m)) for m in msgs3])
    sql = np.array([n(r["sql"]) for r in train])
    per_lang = {}
    for lang in ("english", "hindi", "hinglish", "tamil"):
        qs = [r["question"] for r in train if r["language"] == lang]
        toks = sum(n(q) for q in qs)
        ids = [tok(q, add_special_tokens=False)["input_ids"] for q in qs]
        lossless = sum(tok.decode(i, skip_special_tokens=True).replace(" ", "") == q.replace(" ", "") for i, q in zip(ids, qs))
        unk = sum(i.count(tok.unk_token_id) for i in ids) if tok.unk_token_id is not None else 0
        per_lang[lang] = {"tokens_per_word": round(toks / sum(len(q.split()) for q in qs), 2),
                          "chars_per_token": round(sum(len(q) for q in qs) / toks, 2),
                          "lossless_roundtrip": f"{lossless}/{len(qs)}", "unk_tokens": unk}
    res[name] = {"vocab": len(tok), "context_window": ctx,
                 "prompt_tokens_k0": {"mean": round(float(p0.mean()), 1), "max": int(p0.max())},
                 "prompt_tokens_k3": {"mean": round(float(p3.mean()), 1), "max": int(p3.max())},
                 "fits_k0_with_512_out": f"{int((p0 + 512 <= ctx).sum())}/{len(p0)}",
                 "fits_k3_with_512_out": f"{int((p3 + 512 <= ctx).sum())}/{len(p3)}",
                 "fits_k0_prompt_only": f"{int((p0 < ctx).sum())}/{len(p0)}",
                 "gold_sql_tokens": {"mean": round(float(sql.mean()), 1), "p95": int(np.percentile(sql, 95)), "max": int(sql.max())},
                 "per_language": per_lang}
out = ROOT / "experiments/dslm/m3_tokenizers.json"
out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1))
