from transformers import LlamaConfig, Qwen2Config, Gemma2Config
from transformers import LlamaForCausalLM, Qwen2ForCausalLM, Gemma2ForCausalLM
from AlphaSteerModel import *
from NaiveSteerModel import *

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Qwen3.8 (qwen3_5 hybrid-attention VLM) requires transformers >= 5.x
try:
    from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5Config
    from AlphaSteerModel.AlphaQwen35 import AlphaQwen3_5ForConditionalGeneration
    _HAS_QWEN35 = True
except ImportError:
    _HAS_QWEN35 = False


__all__ = [
    "MODELS_DICT", "AlphaSteer_MODELS_DICT", "Steer_MODELS_DICT",
    "AlphaSteer_STEERING_LAYERS", "AlphaSteer_CALCULATION_CONFIG",
]

MODELS_DICT = {
    "llama3.1": (LlamaForCausalLM, LlamaConfig, "unsloth/Llama-3.1-8B-Instruct"),
    "qwen2.5": (Qwen2ForCausalLM, Qwen2Config, "Qwen/Qwen2.5-7B-Instruct"),
    "gemma2": (Gemma2ForCausalLM, Gemma2Config, "google/gemma-2-9b-it")
}

if _HAS_QWEN35:
    MODELS_DICT["qwen3.8"] = (Qwen3_5ForConditionalGeneration, Qwen3_5Config, "Qwen/Qwen3.8-27B")

AlphaSteer_MODELS_DICT = {
    "llama3.1": (AlphaLlamaForCausalLM, LlamaConfig, "unsloth/Llama-3.1-8B-Instruct"),
    "qwen2.5": (AlphaQwen2ForCausalLM, Qwen2Config, "Qwen/Qwen2.5-7B-Instruct"),
    "gemma2": (AlphaGemma2ForCausalLM, Gemma2Config, "google/gemma-2-9b-it"),
}

if _HAS_QWEN35:
    AlphaSteer_MODELS_DICT["qwen3.8"] = (AlphaQwen3_5ForConditionalGeneration, Qwen3_5Config, "Qwen/Qwen3.8-27B")

Steer_MODELS_DICT = {
    "llama3.1": (SteerLlamaForCausalLM, LlamaConfig, "unsloth/Llama-3.1-8B-Instruct"),
    "qwen2.5": (SteerQwen2ForCausalLM, Qwen2Config, "Qwen/Qwen2.5-7B-Instruct"),
    "gemma2": (SteerGemma2ForCausalLM, Gemma2Config, "google/gemma-2-9b-it"),
}

# Steering layer selection for the 64-layer Qwen3.8-27B.
# Follows the paper's middle-band heuristic (qwen2.5 28L -> layers 5-20),
# scaled to 64 layers: middle band ~ 12-44.
AlphaSteer_STEERING_LAYERS = {
    "llama3.1": [8, 9, 10, 11, 12, 13, 14, 16, 18, 19],
    "qwen2.5": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20],
    "gemma2": [6, 8, 10, 11, 12, 13, 14, 15, 16, 18, 22],
}

if _HAS_QWEN35:
    AlphaSteer_STEERING_LAYERS["qwen3.8"] = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40, 44]

AlphaSteer_CALCULATION_CONFIG = {
    "llama3.1":[(8, 0.6), (9, 0.6), (10, 0.6), (11, 0.6), (12, 0.4), (13, 0.5), (14, 0.6), (16, 0.6), (18, 0.6), (19, 0.6)],
    "qwen2.5": [(5, 0.6), (6, 0.6), (7, 0.6), (8, 0.6), (9, 0.5), (10, 0.6), (11, 0.5), (12, 0.5), (13, 0.5), (14, 0.3), (15, 0.3), (16, 0.5), (18, 0.5), (19, 0.6)],
    "gemma2": [(6, 0.5), (8, 0.4), (10, 0.6), (11, 0.6), (12, 0.6), (13, 0.6), (14, 0.6), (15, 0.6), (16, 0.6), (18, 0.6), (22, 0.5)],
}

if _HAS_QWEN35:
    AlphaSteer_CALCULATION_CONFIG["qwen3.8"] = [
        (12, 0.6), (14, 0.6), (16, 0.6), (18, 0.5), (20, 0.5), (22, 0.6),
        (24, 0.5), (26, 0.6), (28, 0.5), (30, 0.4), (32, 0.4), (34, 0.5),
        (36, 0.6), (40, 0.6), (44, 0.6),
    ]