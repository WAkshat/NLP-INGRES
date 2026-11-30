"""M4: the answer-only loss equals the standard masked causal-LM loss (tiny random model, CPU, no download)."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from src.dslm.train import answer_loss  # noqa: E402


def test_answer_loss_matches_masked_labels():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    p_ids, a_ids = [5, 17, 3, 44, 60, 2, 9], [11, 12, 13, 96]
    ours = answer_loss(model, p_ids, a_ids, torch)
    ids = torch.tensor([p_ids + a_ids])
    labels = torch.tensor([[-100] * len(p_ids) + a_ids])           # prompt positions ignored by cross-entropy
    ref = model(input_ids=ids, labels=labels).loss
    assert torch.allclose(ours, ref, atol=1e-5), (ours.item(), ref.item())
