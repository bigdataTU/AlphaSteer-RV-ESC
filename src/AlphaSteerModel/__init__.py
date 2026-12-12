
from .AlphaLlama import AlphaLlamaForCausalLM
from .AlphaQwen import AlphaQwen2ForCausalLM
from .AlphaGemma import AlphaGemma2ForCausalLM

try:
    # requires transformers >= 5.x (qwen3_5 architecture, e.g. Qwen3.8-27B)
    from .AlphaQwen35 import AlphaQwen3_5ForConditionalGeneration
    _HAS_QWEN35 = True
except ImportError:
    _HAS_QWEN35 = False

try:
    # NEW method: direct-RV steering variants (extends AlphaQwen35, additive only)
    from .AlphaQwen35RV import AlphaQwen3_5RVForConditionalGeneration
    _HAS_QWEN35_RV = True
except ImportError:
    _HAS_QWEN35_RV = False

__all__ = [
    'AlphaLlamaForCausalLM',
    'AlphaQwen2ForCausalLM',
    'AlphaGemma2ForCausalLM'
]

if _HAS_QWEN35:
    __all__.append('AlphaQwen3_5ForConditionalGeneration')
if _HAS_QWEN35_RV:
    __all__.append('AlphaQwen3_5RVForConditionalGeneration')