"""Last-hidden-state adapter for the paired-prompt ParticleGAN experiment."""

import torch
from particle_sliders.anima_v2 import PG_SOURCE_PROFILE
from particle_sliders.audio import ARLastHiddenResponseAdapter


class HiddenStateResponse(ARLastHiddenResponseAdapter):
    family = "qwen4-35b-a3b-text"

    def __init__(self, tower, tokenizer, slider, *, model_identity):
        super().__init__(tower, slider, model_identity=model_identity,
                         pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain="continuous")
        # Keep the native branch tree available to the formulation and FULL identity.
        self.network = slider
        self.tokenizer = tokenizer

    def encode(self, text):
        return tuple(self.tokenizer(text, return_tensors="pt").input_ids[0].tolist())

    def _hidden(self, ids):
        device = next(self.model.parameters()).device
        batch = torch.tensor([ids], device=device, dtype=torch.long)
        outputs = self.model(input_ids=batch, use_cache=False)
        return outputs.last_hidden_state[:, -1, :]

    @torch.no_grad()
    def response(self, *, prompt, strength=1.0, seed=0):
        return self._response(self.encode(prompt), scale=strength)[0].cpu()
