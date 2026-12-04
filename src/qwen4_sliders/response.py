"""Last-hidden-state response adapter over a frozen Qwen4 checkpoint.

The response the ParticleGAN game matches on is the model's final-token
last hidden state for a prompt — a continuous 2048-wide vector — sampled
with the slider at a given strength. This adapter is deliberately thin:
it owns encoding, the forward pass, and strength application, and leaves
the game itself to Particle Sliders Core (see training.py).

Only used on the production training path; not exercised by the CPU
contract tests.
"""
from __future__ import annotations

import torch


class HiddenStateResponse:
    def __init__(self, model, tokenizer, slider):
        self.model = model
        self.tokenizer = tokenizer
        self.slider = slider
        self.network = slider

    def encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt").input_ids[0]

    @torch.no_grad()
    def last_hidden(self, ids) -> torch.Tensor:
        device = next(self.model.parameters()).device
        batch = ids.to(device).unsqueeze(0)
        outputs = self.model.model.language_model(
            input_ids=batch, output_hidden_states=False
        )
        return outputs.last_hidden_state[0, -1].float().cpu()

    def prepare(self, row):
        return row

    def response(self, *, prompt, strength=1.0, seed=0):
        ids = self.encode(prompt)
        with self.slider.scaled(strength):
            return self.last_hidden(ids)
