import torch

from prime_rl.trainer.models.gpt_oss import GptOssConfig
from prime_rl.trainer.models.gpt_oss import GptOssForCausalLM as PrimeRLGptOssForCausalLM


def _config() -> GptOssConfig:
    return GptOssConfig(
        num_hidden_layers=1,
        num_local_experts=4,
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        num_experts_per_tok=2,
        sliding_window=4,
        rope_parameters={"rope_type": "default", "rope_theta": 150000.0},
        attn_implementation="flash_attention_4",
        use_cache=False,
    )


def test_gpt_oss_checkpoint_conversion_roundtrip():
    with torch.device("meta"):
        model = PrimeRLGptOssForCausalLM(_config())

    prime_state_dict = {name: torch.randn(tensor.shape) for name, tensor in model.state_dict().items()}
    expected_prime = {name: tensor.clone() for name, tensor in prime_state_dict.items()}
    hf_state_dict = model.convert_to_hf(prime_state_dict)

    assert model.is_hf_state_dict(hf_state_dict)
    assert not model.is_prime_state_dict(hf_state_dict)

    roundtrip = model.convert_to_prime(hf_state_dict)
    assert roundtrip.keys() == expected_prime.keys()
    for name, tensor in roundtrip.items():
        torch.testing.assert_close(tensor, expected_prime[name])
