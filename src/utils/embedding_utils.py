import pandas as pd
import torch
import numpy as np
import os
import time
import logging 
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

torch.manual_seed(42)
np.random.seed(42)

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


def _is_vlm_model(model_name_or_path: str) -> bool:
    """VLM checkpoints (e.g. Qwen3.8 qwen3_5) need the image-text auto class:
    their weight keys are namespaced under model.language_model.* and
    AutoModelForCausalLM would silently drop them."""
    name = str(model_name_or_path).lower()
    return "qwen3.8" in name or "qwen3_8" in name


class EmbeddingExtractor:
    def __init__(self, model_name_or_path, device=None):
        """
        Initialize the embedding extractor with a model.

        Parameters:
        - model_name_or_path: The name or path of the model to load
        """
        # Use multi-GPU balanced sharding to avoid OOM on single card
        self.device = device  # kept for backward compat, but model uses device_map
        self.is_vlm = _is_vlm_model(model_name_or_path)
        logger.info(f"Loading model from {model_name_or_path} (vlm={self.is_vlm})")

        self.config = AutoConfig.from_pretrained(model_name_or_path)
        text_config = getattr(self.config, "text_config", self.config)
        self.num_layers = text_config.num_hidden_layers

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Use device_map="balanced" to shard model across all visible GPUs.
        # Qwen3.8-27B is ~56GB: cap per-GPU memory and offload the rest to CPU
        # so that forward activations (output_hidden_states) don't OOM.
        if self.is_vlm:
            from transformers import AutoModelForImageTextToText
            max_memory = {i: "32GiB" for i in range(torch.cuda.device_count())}
            max_memory["cpu"] = "96GiB"
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_name_or_path,
                device_map="auto",
                max_memory=max_memory,
                torch_dtype=torch.bfloat16
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                device_map="balanced",
                torch_dtype=torch.bfloat16
            )
        
        # When using device_map, inputs must be placed on the first param's device
        self.input_device = next(self.model.parameters()).device
        logger.info(f"Model loaded successfully (device_map=balanced), input_device={self.input_device}")
        logger.info(f"Number of layers: {self.num_layers}")
    def extract_embeddings(self, prompts, batch_size, layers):
        """
        Extract embeddings from the model for given prompts.
        
        Parameters:
        - prompts: List of prompts to extract embeddings from
        - batch_size: Batch size for processing
        - layers: List of layer indices to extract embeddings from
        
        Returns:
        - H: Tensor of shape [num_prompts, num_layers, hidden_dim]
        """
        messages = [{"role": "user", "content": prompt} for prompt in prompts]
        # Qwen3.8 thinking mode is ON by default -> disable for stable prompt states
        template_kwargs = {"enable_thinking": False} if self.is_vlm else {}
        formatted_prompts = [
            self.tokenizer.apply_chat_template(
                [message], tokenize=False, add_generation_prompt=True, **template_kwargs)
            for message in messages
        ]
        
        resid_pre_cache = {i: [] for i in layers}
        
        for i in tqdm(range(0, len(prompts), batch_size)):
            
            batch_prompts = formatted_prompts[i:i+batch_size]
            batch_inputs = self.tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=1536,
                return_tensors="pt"
            ).to(self.input_device)
            
            with torch.no_grad():
                outputs = self.model(**batch_inputs, output_hidden_states=True)

            for layer_idx in layers:
                resid_pre_cache[layer_idx].append(
                    outputs.hidden_states[layer_idx][:, -1, :].detach().to('cpu')) 
            
            outputs = None
            torch.cuda.empty_cache()
            
        resid_pre_benign_embs = {
            layer: torch.cat(resid_pre_cache[layer], dim=0)
            for layer in layers}
        logger.info(f"resid_pre_benign_embs[{layers[0]}].shape: {resid_pre_benign_embs[layers[0]].shape}")
        
        H = torch.stack(list(resid_pre_benign_embs.values()), dim=1)
        logger.info(f"H's shape: {H.shape}")
        return H