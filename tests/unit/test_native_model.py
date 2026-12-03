import pytest
import torch

from forgemind.models.native import NativeConfig, NativeTransformer


def tiny_config(**overrides):
    values = {
        "vocab_size": 97,
        "context_length": 16,
        "num_layers": 2,
        "hidden_size": 32,
        "num_heads": 4,
        "ffn_size": 96,
        "dropout": 0.0,
        "tie_embeddings": True,
    }
    values.update(overrides)
    return NativeConfig(**values)


def test_forward_returns_batch_sequence_vocabulary_logits():
    model = NativeTransformer(tiny_config())
    token_ids = torch.randint(0, 97, (3, 11))

    logits = model(token_ids)

    assert logits.shape == (3, 11, 97)


def test_causal_attention_prevents_future_tokens_affecting_past_logits():
    model = NativeTransformer(tiny_config()).eval()
    original = torch.tensor([[1, 2, 3, 4, 5]])
    changed_future = torch.tensor([[1, 2, 3, 40, 41]])

    with torch.no_grad():
        original_logits = model(original)
        changed_logits = model(changed_future)

    torch.testing.assert_close(
        original_logits[:, :3, :],
        changed_logits[:, :3, :],
        rtol=0,
        atol=1e-6,
    )


def test_model_has_finite_gradients_for_next_token_objective():
    model = NativeTransformer(tiny_config())
    token_ids = torch.randint(0, 97, (2, 9))
    logits = model(token_ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, 97),
        token_ids[:, 1:].reshape(-1),
    )

    loss.backward()

    assert torch.isfinite(loss)
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(torch.isfinite(grad).all() for grad in gradients)


def test_initial_native_preset_is_within_approved_parameter_target():
    model = NativeTransformer(NativeConfig.initial_native())
    count = model.parameter_count()

    assert count == 11_069_696
    assert 8_000_000 <= count <= 15_000_000
    assert model.parameter_count(trainable_only=True) == count


def test_hidden_size_must_be_divisible_by_attention_heads():
    with pytest.raises(ValueError, match="divisible"):
        tiny_config(hidden_size=30, num_heads=4)


def test_input_longer_than_context_is_rejected():
    model = NativeTransformer(tiny_config(context_length=8))
    token_ids = torch.randint(0, 97, (1, 9))

    with pytest.raises(ValueError, match="context_length"):
        model(token_ids)


def test_token_embedding_and_output_projection_are_tied():
    model = NativeTransformer(tiny_config(tie_embeddings=True))

    assert model.lm_head.weight is model.token_embeddings.weight


def test_non_integer_token_ids_are_rejected():
    model = NativeTransformer(tiny_config())
    token_ids = torch.randn(1, 4)

    with pytest.raises(TypeError, match="integer"):
        model(token_ids)
