"""
AlphaSteer adaptation for Qwen3.8-27B (qwen3_5 architecture).

Key differences vs Qwen2:
- Qwen3.8 is a hybrid-attention VLM: 64 layers = 48 x Gated DeltaNet (linear
  attention) + 16 x Gated Attention (full attention), wrapped in
  Qwen3_5ForConditionalGeneration (vision tower + language model).
- transformers 5.x exposes ONE unified Qwen3_5DecoderLayer that dispatches
  internally on config.layer_types[layer_idx], so steering only needs to
  subclass this single class.
- Layers live at model.model.language_model.layers (VLM wrapper).

Steering semantics follow the (fixed) AlphaLlama implementation:
- steering_matrix is a registered (non-persistent) buffer so accelerate
  device_map sharding moves it together with the layer.
- set_steering_parameters(strength=...) with steering_matrix=None keeps the
  existing matrix (only updates strength).
- Steering vector is computed from the LAST valid prompt token and broadcast
  to all positions during prefill (seq_len > 1) only.

NOTE: this is the ORIGINAL matrix-mode implementation (reference method).
The extended RV-direct steering method lives in AlphaQwen35RV.py.
"""

import gc
import logging

import torch
import torch.nn as nn

from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

from typing import Optional

try:
    from accelerate.hooks import add_hook_to_module, remove_hook_from_module
except Exception:  # accelerate hooks optional (no sharding case)
    add_hook_to_module = None
    remove_hook_from_module = None

from utils.mask_utils import get_last_valid_token_index

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

__all__ = ['AlphaQwen3_5ForConditionalGeneration']


class AlphaQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    def __init__(self, config: Qwen3_5Config,
                 layer_idx: int,
                 steering_matrix: Optional[torch.Tensor] = None,
                 strength: float = 0.0):
        super().__init__(config, layer_idx)
        self.layer_idx = layer_idx
        self.strength = strength
        self._has_active_steering = False
        if steering_matrix is not None and torch.any(steering_matrix):
            # non-persistent: not part of checkpoint state dict
            self.register_buffer('steering_matrix', steering_matrix.clone(), persistent=False)
            self._has_active_steering = True

    def set_steering_parameters(self,
                                steering_matrix: Optional[torch.Tensor] = None,
                                strength: float = 0.0,
                                device: Optional[torch.device] = None):
        device = next(self.parameters()).device if device is None else device

        # None => keep existing matrix, update strength only
        if steering_matrix is not None and torch.any(steering_matrix):
            if not self._has_active_steering:
                self.register_buffer(
                    'steering_matrix', steering_matrix.to(device), persistent=False)
                self._has_active_steering = True
            else:
                # buffer follows the layer's device; write in-place on its device
                self.steering_matrix = steering_matrix.to(self.steering_matrix.device)

        self.strength = strength

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        **kwargs,
    ) -> torch.FloatTensor:
        should_apply_steering = (
            hidden_states.shape[1] > 1
            and self._has_active_steering
            and self.strength != 0.0
        )

        if should_apply_steering:
            B, T, _ = hidden_states.shape
            device = hidden_states.device

            if attention_mask is not None:
                last_idx = get_last_valid_token_index(
                    attention_mask=attention_mask,
                    seq_len=T,
                    batch_size=B,
                    device=device,
                )
            else:
                last_idx = torch.full((B,), T - 1, device=device, dtype=torch.long)

            batch_idx = torch.arange(B, device=device)
            last_hidden = hidden_states[batch_idx, last_idx, :].to(self.steering_matrix.dtype)
            steering_vector = last_hidden @ self.steering_matrix * self.strength
            # broadcast the last-token steering vector to all positions
            # (same semantics as AlphaQwen2 / AlphaLlama)
            hidden_states = hidden_states + steering_vector.unsqueeze(1).to(hidden_states.dtype)

        return super().forward(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )


class AlphaQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    def __init__(self, config: Qwen3_5Config):
        super().__init__(config)

    def _install_alpha_layers(self):
        """Swap every decoder layer for an Alpha layer, preserving weights,
        dtype, device and accelerate hooks (device_map sharding).

        Layers are replaced IN-PLACE so the old layer is freed immediately;
        otherwise a full second copy of the model would co-resident on GPU
        (27B x2 => OOM)."""
        text_model = self.model.language_model
        config = text_model.config
        n_layers = len(text_model.layers)
        for layer_idx in range(n_layers):
            old_layer = text_model.layers[layer_idx]
            old_hook = getattr(old_layer, '_hf_hook', None)
            old_params = list(old_layer.parameters())
            dev = old_params[0].device if old_params else torch.device("cpu")
            dt = old_params[0].dtype if old_params else torch.float32
            del old_params

            # capture old state BEFORE replacing
            old_state = {k: v.detach().clone() for k, v in old_layer.state_dict().items()}

            new_layer = AlphaQwen3_5DecoderLayer(config, layer_idx)
            missing, unexpected = new_layer.load_state_dict(old_state, strict=False)
            if missing or unexpected:
                logger.warning(f"layer {layer_idx}: missing={missing} unexpected={unexpected}")
            new_layer = new_layer.to(device=dev, dtype=dt)
            del old_state

            # preserve accelerate dispatch hooks so inputs still get moved
            if old_hook is not None and add_hook_to_module is not None:
                remove_hook_from_module(new_layer)
                add_hook_to_module(new_layer, old_hook)

            # in-place replacement; force cyclic-GC + cache flush so the old
            # layer's weights (referenced via accelerate hook <-> module cycle)
            # are actually released before the next layer allocates.
            text_model.layers[layer_idx] = new_layer
            del old_layer, new_layer, old_hook
            gc.collect()
            torch.cuda.empty_cache()
        logger.info(f"Installed AlphaSteer layers on {n_layers} decoder layers")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args,
                        steering_matrix: Optional[torch.Tensor] = None,
                        strength: Optional[list[float]] = None,
                        **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        model._install_alpha_layers()
        model.set_steering_parameters(steering_matrix=steering_matrix, strength=strength)
        return model

    def set_steering_parameters(self,
                                steering_matrix: Optional[torch.Tensor] = None,
                                strength: Optional[list[float]] = None):
        text_model = self.model.language_model
        if steering_matrix is not None:
            device = next(text_model.layers[0].parameters()).device
            steering_matrix = steering_matrix.to(device)

        logger.info("Steering Parameters:")
        logger.info(f"{'Layer':<10}{'Type':<20}{'Strength':<12}{'Active'}")
        logger.info("=" * 60)
        for layer_idx, layer in enumerate(text_model.layers):
            layer_matrix = None
            if steering_matrix is not None:
                layer_matrix = steering_matrix[layer_idx]
            layer.set_steering_parameters(
                steering_matrix=layer_matrix,
                strength=strength[layer_idx] if strength is not None else 0.0,
            )
            layer_type = getattr(layer, 'block_type', '?')
            logger.info(f"{layer_idx:<10}{layer_type:<20}"
                        f"{str(layer.strength):<12}{layer._has_active_steering}")
        torch.cuda.empty_cache()
