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


def test_pack_layout_isolation_positions_and_loss_mask():
    from src.dslm.train import pack_allowed, pack_layout
    prefix = [5, 17, 3, 44]
    suffixes = [([70, 71, 11, 12, 13], 3), ([80, 14, 15], 2), ([90, 91, 92, 16], 1)]
    lay = pack_layout(prefix, suffixes)
    allowed = pack_allowed(lay["owner"], torch)
    own, L = lay["owner"], len(prefix)
    for q in range(len(own)):
        for k in range(len(own)):
            expect = k <= q and (own[k] == -1 or own[k] == own[q])
            assert bool(allowed[q, k]) == expect                 # isolation: no example sees another example
    start = L
    for e, (s, a) in enumerate(suffixes):                        # positions restart after the prefix for every example
        assert lay["pos"][start:start + len(s)] == list(range(L, L + len(s)))
        start += len(s)
    assert [lay["ids"][k + 1] for k in lay["keep"]] == lay["targets"]        # kept logits predict exactly the targets
    assert lay["targets"] == [t for s, a in suffixes for t in s[-a:]]        # targets = answer tokens only (loss mask)
    assert all(own[k + 1] >= 0 for k in lay["keep"])                         # never a prefix token as a target


def test_packed_loss_and_gradients_equal_separate_passes():
    from src.dslm.train import packed_loss
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
                                   attn_implementation="sdpa")
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    prefix = [5, 17, 3, 44, 60, 2, 9, 31]
    suffixes = [([70, 71, 11, 12, 13], 3), ([80, 14, 15], 2), ([90, 91, 92, 16, 17, 18, 19], 4)]   # (ids, answer len)

    model.zero_grad()
    sep = sum(answer_loss(model, prefix + s[:-a], s[-a:], torch) for s, a in suffixes) / len(suffixes)
    sep.backward()
    g_sep = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    packed = packed_loss(model, prefix, suffixes, torch)
    packed.backward()
    g_pk = [p.grad.clone() for p in model.parameters()]
    assert torch.allclose(sep, packed, atol=1e-5), (sep.item(), packed.item())
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g_sep, g_pk))
