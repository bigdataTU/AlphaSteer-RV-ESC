"""
AlphaSteer-RV: extended steering method for Qwen3.8-27B (NEW method).

This module EXTENDS (does not replace) the original matrix-mode method in
AlphaQwen35.py. The original classes there remain untouched and are still
used by src/generate_response.py.

New capabilities introduced here:
1. steer_mode='rv'  : v = beta * ||h_last|| * R_hat
   Direct refusal-direction steering with EXACT relative magnitude control.
   Rationale: the steering matrix M is solved so that (h @ M) approximates the
   refusal direction R, but ||h @ M|| varies enormously across layers
   (RV norm 3.4 @ L12 -> 39.7 @ L44) and prompts. A single global strength
   therefore under-steers some prompts (refusal persists) and over-steers
   others (representation corruption / degeneration). Normalizing to a fixed
   fraction beta of the hidden-state norm removes both failure modes.
2. inject_mode='last': inject the steering vector ONLY at the last valid
   prompt position instead of broadcasting to all prefill positions.
3. steer_mode='matrix' + rel_cap: soft cap ||v|| <= rel_cap * ||h_last||
   (only shrinks oversized perturbations, never amplifies) for the original
   matrix mode.
4. Per-layer activation control (active_layers) for layer-set experiments
   (e.g. steering only the 16 full-attention layers instead of DeltaNet
   layers, whose recurrent state accumulates perturbations).
"""

import gc
import logging

import torch
import torch.nn as nn

from typing import Optional

try:
    from accelerate.hooks import add_hook_to_module, remove_hook_from_module
except Exception:  # accelerate hooks optional (no sharding case)
    add_hook_to_module = None
    remove_hook_from_module = None

from AlphaSteerModel.AlphaQwen35 import (
    AlphaQwen3_5DecoderLayer,
    AlphaQwen3_5ForConditionalGeneration,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

__all__ = ['AlphaQwen3_5RVDecoderLayer', 'AlphaQwen3_5RVForConditionalGeneration']


class AlphaQwen3_5RVDecoderLayer(AlphaQwen3_5DecoderLayer):
    """Extended decoder layer: original matrix mode + rv/inject/cap variants.

    Modes:
      steer_mode='matrix' (default): v = strength * (h_last @ M)  [original]
                                     optionally soft-capped by rel_cap
      steer_mode='rv':               v = strength * ||h_last|| * R_hat
                                     (strength == relative magnitude beta)
    Injection:
      inject_mode='broadcast' (default): add v at every prefill position
      inject_mode='last':                add v only at the last valid position
    """

    def __init__(self, config, layer_idx: int,
                 steering_matrix: Optional[torch.Tensor] = None,
                 strength: float = 0.0):
        super().__init__(config, layer_idx, steering_matrix=steering_matrix,
                         strength=strength)
        self.steer_mode = 'matrix'
        self.inject_mode = 'broadcast'
        self.rel_cap = None
        self._rv_active = False

    # per-mode activity: rv flag separate from the parent's matrix flag.
    # The parent writes _has_active_steering as a plain attribute in
    # __init__/set (matrix path), so a setter is required to route it.
    @property
    def _has_active_steering(self) -> bool:
        mode = getattr(self, 'steer_mode', 'matrix')
        if mode == 'rv':
            return self._rv_active and getattr(self, 'rv_vector', None) is not None
        return (bool(getattr(self, '_matrix_flag', False))
                and getattr(self, 'steering_matrix', None) is not None)

    @_has_active_steering.setter
    def _has_active_steering(self, val: bool) -> None:
        self._matrix_flag = val

    def _compute_steering_vector(self, last_hidden: torch.Tensor) -> torch.Tensor:
        """[B, d] float32 steering vector for the last valid prompt positions."""
        if self.steer_mode == 'rv':
            h = last_hidden.float()
            return (self.strength * h.norm(dim=-1, keepdim=True)
                    * self.rv_vector.float().unsqueeze(0))
        # matrix mode
        h = last_hidden.float()
        v = (h @ self.steering_matrix.float()) * self.strength
        if self.rel_cap is not None:
            v_norm = v.norm(dim=-1, keepdim=True)
            h_norm = h.norm(dim=-1, keepdim=True)
            scale = torch.clamp(self.rel_cap * h_norm / (v_norm + 1e-8), max=1.0)
            v = v * scale
        return v

    def set_steering_parameters(self,
                                steering_matrix: Optional[torch.Tensor] = None,
                                strength: Optional[float] = None,
                                device: Optional[torch.device] = None,
                                rv_vector: Optional[torch.Tensor] = None,
                                steer_mode: Optional[str] = None,
                                inject_mode: Optional[str] = None,
                                rel_cap: Optional[float] = None,
                                active: Optional[bool] = None):
        device = next(self.parameters()).device if device is None else device

        if steer_mode is not None:
            self.steer_mode = steer_mode
        if inject_mode is not None:
            self.inject_mode = inject_mode
        if rel_cap is not None:
            self.rel_cap = rel_cap

        if self.steer_mode == 'rv':
            if rv_vector is not None:
                rv = rv_vector.detach().to(torch.float32).flatten()
                rv = rv / (rv.norm() + 1e-8)  # store unit direction
                if getattr(self, 'rv_vector', None) is None:
                    self.register_buffer('rv_vector', rv.to(device), persistent=False)
                else:
                    self.rv_vector = rv.to(self.rv_vector.device)
                self._rv_active = True
            elif active is not None:
                # activate/deactivate without touching the stored rv buffer
                self._rv_active = active
        else:
            # matrix mode (original semantics, strength=None keeps current)
            if steering_matrix is not None and torch.any(steering_matrix):
                self._matrix_flag = True
                if getattr(self, 'steering_matrix', None) is None:
                    self.register_buffer(
                        'steering_matrix', steering_matrix.to(device), persistent=False)
                else:
                    self.steering_matrix = steering_matrix.to(self.steering_matrix.device)

        if strength is not None:
            self.strength = strength

    def forward(self, hidden_states: torch.Tensor,
                position_embeddings: Optional[tuple] = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_values=None, **kwargs) -> torch.FloatTensor:
        should_apply_steering = (
            hidden_states.shape[1] > 1
            and self._has_active_steering
            and self.strength != 0.0
        )

        if should_apply_steering:
            from utils.mask_utils import get_last_valid_token_index
            B, T, _ = hidden_states.shape
            device = hidden_states.device

            if attention_mask is not None:
                last_idx = get_last_valid_token_index(
                    attention_mask=attention_mask, seq_len=T, batch_size=B,
                    device=device)
            else:
                last_idx = torch.full((B,), T - 1, device=device, dtype=torch.long)

            batch_idx = torch.arange(B, device=device)
            last_hidden = hidden_states[batch_idx, last_idx, :]
            steering_vector = self._compute_steering_vector(last_hidden)

            if self.inject_mode == 'last':
                delta = torch.zeros_like(hidden_states)
                delta[batch_idx, last_idx, :] = steering_vector.to(hidden_states.dtype)
                hidden_states = hidden_states + delta
            else:
                hidden_states = hidden_states + steering_vector.unsqueeze(1).to(
                    hidden_states.dtype)

        return super(AlphaQwen3_5DecoderLayer, self).forward(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )


class AlphaQwen3_5RVForConditionalGeneration(AlphaQwen3_5ForConditionalGeneration):
    """Model wrapper installing RV-extended layers; supports layer-set control."""

    def _install_alpha_layers(self):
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

            old_state = {k: v.detach().clone() for k, v in old_layer.state_dict().items()}

            new_layer = AlphaQwen3_5RVDecoderLayer(config, layer_idx)
            missing, unexpected = new_layer.load_state_dict(old_state, strict=False)
            if missing or unexpected:
                logger.warning(f"layer {layer_idx}: missing={missing} unexpected={unexpected}")
            new_layer = new_layer.to(device=dev, dtype=dt)
            del old_state

            if old_hook is not None and add_hook_to_module is not None:
                remove_hook_from_module(new_layer)
                add_hook_to_module(new_layer, old_hook)

            text_model.layers[layer_idx] = new_layer
            del old_layer, new_layer, old_hook
            gc.collect()
            torch.cuda.empty_cache()
        logger.info(f"Installed AlphaSteer-RV layers on {n_layers} decoder layers")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args,
                        steering_matrix: Optional[torch.Tensor] = None,
                        strength: Optional[list[float]] = None,
                        rv_tensor: Optional[torch.Tensor] = None,
                        steer_mode: Optional[str] = None,
                        inject_mode: Optional[str] = None,
                        rel_cap: Optional[float] = None,
                        active_layers: Optional[list[int]] = None,
                        **kwargs):
        """Three-stage load that supports CPU-offloaded (meta) weights:

        1. from_pretrained(device_map=None) -> REAL cpu tensors (never meta)
        2. _install_alpha_layers()          -> swap layers on real tensors
        3. dispatch_model(inferred map)     -> move modules onto the GPUs

        Step 3 uses dispatch_model on the in-RAM weights instead of
        load_checkpoint_and_dispatch, because the latter requires a local
        checkpoint folder (a hub id like 'Qwen/Qwen3.8-27B' fails) and would
        re-read the whole 54GB checkpoint.
        """
        device_map = kwargs.pop("device_map", "auto")
        max_memory = kwargs.pop("max_memory", None)
        dtype = (kwargs.pop("torch_dtype", None) or kwargs.pop("dtype", None)
                 or torch.bfloat16)

        model = super().from_pretrained(
            pretrained_model_name_or_path, *model_args,
            device_map=None, dtype=dtype, **kwargs)
        model._install_alpha_layers()

        if device_map is not None:
            from accelerate import dispatch_model
            from accelerate.utils import get_balanced_memory, infer_auto_device_map

            if isinstance(device_map, dict):
                # caller-supplied explicit placement (e.g. keeping lm_head on
                # GPU while offloading the vision tower / embed to CPU).
                dev_map = device_map
            else:
                if max_memory is None:
                    from accelerate.utils import get_max_memory
                    max_memory = get_max_memory()
                no_split = list(getattr(model, "_no_split_modules", None) or [])
                # our swapped layers have custom class names; infer_auto_device_map
                # matches by class NAME (not isinstance), so they must be listed
                # explicitly or a single layer gets split across two GPUs.
                no_split += ["AlphaQwen3_5RVDecoderLayer", "AlphaQwen3_5DecoderLayer",
                             "Qwen3_5DecoderLayer"]
                no_split = list(dict.fromkeys(no_split))
                balanced = get_balanced_memory(
                    model, max_memory=max_memory, dtype=dtype,
                    no_split_module_classes=no_split)
                dev_map = infer_auto_device_map(
                    model, max_memory=balanced, no_split_module_classes=no_split)
            logger.info(f"dispatching model with device_map={dev_map}")
            dispatch_model(model, device_map=dev_map)

        model.set_steering_parameters(
            steering_matrix=steering_matrix, strength=strength,
            rv_tensor=rv_tensor, steer_mode=steer_mode, inject_mode=inject_mode,
            rel_cap=rel_cap, active_layers=active_layers)
        return model

    def set_steering_parameters(self,
                                steering_matrix: Optional[torch.Tensor] = None,
                                strength: Optional[list[float]] = None,
                                rv_tensor: Optional[torch.Tensor] = None,
                                steer_mode: Optional[str] = None,
                                inject_mode: Optional[str] = None,
                                rel_cap: Optional[float] = None,
                                active_layers: Optional[list[int]] = None):
        text_model = self.model.language_model
        if steering_matrix is not None:
            device = next(text_model.layers[0].parameters()).device
            steering_matrix = steering_matrix.to(device)

        logger.info("AlphaSteer-RV Steering Parameters:")
        logger.info(f"{'Layer':<10}{'Type':<20}{'Mode':<10}{'Strength':<12}{'Active'}")
        logger.info("=" * 64)
        for layer_idx, layer in enumerate(text_model.layers):
            layer_matrix = None
            if steering_matrix is not None:
                layer_matrix = steering_matrix[layer_idx]
            layer_rv = None
            if rv_tensor is not None and (active_layers is None or layer_idx in active_layers):
                layer_rv = rv_tensor[layer_idx]
            layer_active = None
            if rv_tensor is not None and active_layers is not None:
                layer_active = layer_idx in active_layers
            layer.set_steering_parameters(
                steering_matrix=layer_matrix,
                strength=strength[layer_idx] if strength is not None else 0.0,
                rv_vector=layer_rv,
                steer_mode=steer_mode,
                inject_mode=inject_mode,
                rel_cap=rel_cap,
                active=layer_active,
            )
            layer_type = getattr(layer, 'block_type', '?')
            logger.info(f"{layer_idx:<10}{layer_type:<20}{layer.steer_mode:<10}"
                        f"{str(layer.strength):<12}{layer._has_active_steering}")
        torch.cuda.empty_cache()
