"""Load oQh checkpoints through the regular mlx-lm / mlx-vlm loaders.

oQh tensors carry no ``.scales``, so the stock loaders leave their modules as
plain ``Linear`` / ``SwitchLinear``. ``nn.Module.load_weights`` is wrapped once:
when the weights hold ``.oqh_signs`` tensors, the matching modules are swapped
for oQh modules before the weights load, then producer fusion is installed.
Version 2 weights (``.tq_words`` tensors) get trellis modules instead.
Weights without oQh tensors take the original path unchanged.
"""

from __future__ import annotations

import logging

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from ..custom_kernels.oqh import fast
from . import format as fmt
from . import runtime, trellis
from .modules import from_tensors

logger = logging.getLogger(__name__)

_SIGNS = ".oqh_signs"
_installed = False


def _swap_modules(model: nn.Module, weights: dict[str, mx.array]) -> int:
    prefixes = [k[: -len(_SIGNS)] for k in weights if k.endswith(_SIGNS)]
    if not prefixes:
        return 0
    leaves = dict(
        tree_flatten(model.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module))
    )
    swapped = {}
    for prefix in prefixes:
        if prefix not in leaves:
            raise ValueError(f"oQh tensor {prefix} has no matching module")
        swapped[prefix] = from_tensors(prefix, weights)
    model.update_modules(tree_unflatten(list(swapped.items())))
    return len(swapped)


def install_load_hook() -> None:
    """Make load_weights understand oQh tensors (idempotent, process wide)."""
    global _installed
    if _installed:
        return
    original = nn.Module.load_weights

    def load_weights(self, file_or_weights, strict: bool = True):
        weights = file_or_weights
        if isinstance(weights, str):
            weights = list(mx.load(weights).items())
        as_dict = dict(weights) if not isinstance(weights, dict) else weights
        if 'model.layers.11.mlp.experts.w1.oqh_signs' in as_dict:
            leaves = dict(tree_flatten(self.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)))
            for root in ('language_model.', ''):
                if root + 'model.layers.11.mlp.switch_mlp.w1' in leaves:
                    mapped = {root + k.replace('.mlp.experts.', '.mlp.switch_mlp.'): v for k,v in as_dict.items()}
                    if len(mapped) != len(as_dict):
                        raise ValueError('expert mapping collision')
                    if not any(k.startswith(root + 'mtp.') for k in leaves):
                        mapped = {k:v for k,v in mapped.items() if not k.startswith(root + 'mtp.')}
                    for key in list(mapped):
                        if key.endswith('.indexer.wk_weights_proj.weight'):
                            base = key.removesuffix('wk_weights_proj.weight')
                            wk, wp = base+'wk', base+'weights_proj'
                            w = mapped.pop(key)
                            n = leaves[wk].weight.shape[0]
                            assert w.shape[0] == n + leaves[wp].weight.shape[0]
                            mapped[wk+'.weight'], mapped[wp+'.weight'] = w[:n], w[n:]
                    def affine(path, module):
                        key = path + '.scales'
                        if key not in mapped or hasattr(module, 'scales') or not hasattr(module, 'to_quantized'):
                            return False
                        width = module.weight.shape[-1]
                        return dict(group_size=width // mapped[key].shape[-1], bits=32 * mapped[path + '.weight'].shape[-1] // width, mode='affine')
                    nn.quantize(self, class_predicate=affine)
                    as_dict = mapped
                    break
        if any(k.endswith(trellis.WORDS) for k in as_dict):
            count = trellis.swap_modules(self, as_dict)
            result = original(self, list(as_dict.items()), strict=strict)
            layers = trellis.install(self)
            logger.info(
                "oQh v2: %d trellis modules loaded, residual fusion in %d layers",
                count,
                layers,
            )
            return result
        if not any(k.endswith(_SIGNS) for k in as_dict):
            return original(self, weights, strict=strict)
        count = _swap_modules(self, as_dict)
        result = original(self, list(as_dict.items()), strict=strict)
        layers = runtime.install(self)
        logger.info(
            "oQh: %d modules loaded, producer fusion in %d layers", count, layers
        )
        return result

    nn.Module.load_weights = load_weights
    _installed = True


def require_native(config: dict) -> None:
    """Refuse an oQh checkpoint up front when this build cannot serve it."""
    if not fmt.is_oqh_config(config):
        return
    block = config[fmt.CONFIG_KEY]
    version = block.get("version") if isinstance(block, dict) else None
    # ValueError: engines pass it through as a load refusal.
    if version == fmt.TRELLIS_VERSION:
        model_type = config.get("model_type")
        if model_type not in fmt.TRELLIS_TYPES:
            raise ValueError(
                f"oQh format version 2 does not support model type {model_type!r}; "
                f"this oMLX reads it for {', '.join(sorted(fmt.TRELLIS_TYPES))}"
            )
        return
    if version != fmt.FORMAT_VERSION:
        raise ValueError(
            f"This checkpoint uses oQh format version {version}; this oMLX reads "
            f"versions {fmt.FORMAT_VERSION} and {fmt.TRELLIS_VERSION}"
        )
    if not fast.has_native():
        raise ValueError(
            "This oQh checkpoint needs the oQh native kernels, which failed to load: "
            f"{fast.import_error()}"
        )
