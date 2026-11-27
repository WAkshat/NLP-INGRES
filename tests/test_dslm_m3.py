"""M3: chat-template system folding and context-overflow handling in the HF backend (no model download needed)."""
import pytest

pytest.importorskip("sqlglot")
from src.dslm import harness as H  # noqa: E402

MSGS = [{"role": "system", "content": "SYSTEM RULES " * 10}, {"role": "user", "content": "Question: q\nSQL:"}]


class Tok:
    def __init__(self, keeps_system):
        self.keeps = keeps_system

    def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True, **kw):
        return "".join(f"<{x['role']}>{x['content']}" for x in m if self.keeps or x["role"] != "system")


def _stub(keeps):
    s = H.HFBackend.__new__(H.HFBackend)
    s.tok, s.fold_system = Tok(keeps), None
    return s


def test_system_kept_when_template_supports_it():
    s = _stub(True)
    out = H.HFBackend.render(s, MSGS)
    assert s.fold_system is False and out.startswith("<system>SYSTEM RULES")


def test_system_folded_into_user_when_template_drops_it():
    s = _stub(False)
    out = H.HFBackend.render(s, MSGS)
    assert s.fold_system is True and out.startswith("<user>SYSTEM RULES") and out.endswith("Question: q\nSQL:")


def test_context_overflow_is_a_failure_not_a_truncation():
    class Ids(dict):
        def to(self, _):
            return self

    class Tok2(Tok):
        def __call__(self, text, **kw):
            import torch
            return Ids(input_ids=torch.zeros((1, 2000), dtype=torch.long))

    pytest.importorskip("torch")
    s = _stub(True)
    s.tok, s.ctx, s.device = Tok2(True), 1024, "cpu"
    s.model = type("M", (), {"device": "cpu"})()
    s.torch = __import__("torch")
    g = H.HFBackend.generate(s, MSGS)
    assert g.extra == {"context_overflow": True} and g.text == "" and g.prompt_tokens == 2000
