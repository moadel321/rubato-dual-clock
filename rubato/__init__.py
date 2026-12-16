"""RUBATO decoupled-clock attention and sequence utilities for Qwen3."""

from rubato.qwen3_patch import (
    CLOCK_RT,
    CLOCK_THINK,
    RubatoLoRALinear,
    RubatoStaticDecodeRunner,
    configure_option_b_lora,
    install_rubato_qwen3,
    rubato_train_forward,
)
from rubato.sequence import (
    IGNORE_INDEX,
    STREAM_SA,
    STREAM_ST,
    STREAM_TT,
    STREAM_UA,
    STREAM_UT,
    RubatoVocab,
    build_decode_grammar,
)

__all__ = [
    "CLOCK_RT",
    "CLOCK_THINK",
    "IGNORE_INDEX",
    "RubatoLoRALinear",
    "RubatoStaticDecodeRunner",
    "RubatoVocab",
    "STREAM_SA",
    "STREAM_ST",
    "STREAM_TT",
    "STREAM_UA",
    "STREAM_UT",
    "build_decode_grammar",
    "configure_option_b_lora",
    "install_rubato_qwen3",
    "rubato_train_forward",
]
