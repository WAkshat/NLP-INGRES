"""Inference optimisations give the same greedy tokens as one-prompt-at-a-time generation (tiny random model, CPU)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("sqlglot")
from src.dslm import harness as H  # noqa: E402


@pytest.fixture(scope="module")
def backend():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
                                   attn_implementation="sdpa")
    b = H.HFBackend.__new__(H.HFBackend)
    b.torch, b.device, b.max_new, b.ctx = torch, "cpu", 10, 256
    b.model = transformers.Qwen3ForCausalLM(cfg).eval()
    b.model.generation_config = transformers.GenerationConfig(eos_token_id=96, pad_token_id=0)
    b.tok = type("T", (), {"pad_token_id": 0, "eos_token_id": 96})()
    b.prefix_ids, b.prefix_cache = None, None
    return b


PREFIX = [5, 17, 3, 44, 60, 2, 9, 31, 12, 50, 61, 7]
ROWS = [PREFIX + [70, 71], PREFIX + [80, 81, 82, 83, 84], PREFIX + [90], PREFIX + [40, 41, 42]]


def test_left_padded_batch_equals_sequential(backend):
    backend.set_prefix(None)
    seq = [backend._gen_rows([r])[0][0] for r in ROWS]
    assert backend._gen_rows(ROWS)[0] == seq


def test_shared_prefix_cache_equals_sequential(backend):
    backend.set_prefix(None)
    seq = [backend._gen_rows([r])[0][0] for r in ROWS]
    backend.set_prefix(PREFIX)
    assert backend._gen_rows(ROWS)[0] == seq
    assert backend._gen_rows(ROWS[:1])[0] == seq[:1]          # batch of one through the cache path
    backend.set_prefix(None)
