"""Builds a runnable ONNX graph *and* its weights directly from
Qwen-Drive-1.0's planning expert (``qwen_drive_planning_expert``) -- the
flow-matching diffusion transformer that turns the VLM's own attention
cache into a driving trajectory. Per ``src/qwen_drive/modeling_qwen_drive.py``'s
own docstring, this -- not the separately-released BEV perception stack in
:mod:`onnxsim.qwen_drive_perception_reconstruct` -- is the component
``QwenDriveForPlanning`` (Qwen-Drive-1.0's actual top-level model class) is
named for: ``"a Qwen3.5 VLM driving a flow-matching planning expert"``. The
perception stack is never imported by ``modeling_qwen_drive.py`` at all; it
is a structurally separate package wired up only from standalone scripts.

Same "known architecture template, hydrate with the checkpoint's own
tensors" approach as the rest of this module family, reusing (the C++
ports of) :mod:`onnxsim.gguf_reconstruct`'s ``_Builder``/``_linear``/``_unsqueeze``/
``_slice_last_dim``/``_rmsnorm`` and :mod:`onnxsim.qwen3_5_reconstruct`'s
``_slice_axis``/``_silu``/``_apply_partial_rope``/``_text_mrope_cos_sin``
unchanged -- the waypoint
rotary embedding (``WaypointRotaryEmbedding`` in ``planning_expert.py``) is
architecturally the *same* interleaved multi-section M-RoPE recomposition
as the VLM's own text rotary embedding (confirmed against real source: both
start every frequency-pair index on the "T" axis, then let H's
``[offset : mrope_section[1]*3 : 3]``/W's ``[offset : mrope_section[2]*3 :
3]`` slices override their own disjoint indices), just applied to a
``[batch, length, heads, head_dim]``-layout tensor instead of the VLM's
``[batch, heads, length, head_dim]`` -- an extra ``unsqueeze(2)`` on the
returned ``cos``/``sin`` (broadcasting over the head axis at position 2
instead of 1) is the only difference, so both helpers are reused verbatim.

Architecture, confirmed against ``src/qwen_drive/planning_expert.py`` and
``configuration_qwen_drive.py`` in ``QwenLM/Qwen-Drive-1.0``:

* ``num_future_points`` waypoint tokens, each fused from seven signals
  (noisy waypoint, its per-channel Fourier features, the flow-matching time
  embedding, an encoding of the re-referenced history pose, a learned
  per-position embedding, and encodings of the raw history
  velocity/acceleration), then run through ``num_hidden_layers`` diffusion-
  transformer layers with AdaLN-Zero conditioning (on time + navigation
  command + ego status) and *joint* attention: every layer's keys/values are
  the concatenation of the (shared, cached) VLM prefix and the waypoint
  tokens' own, so waypoints read the driving scene and each other in one
  attention op, with no causal mask (bidirectional, unlike the VLM itself).
* Flow matching with a clean-endpoint parameterization: starting from
  Gaussian noise, ``num_steps`` Euler integration steps each predict the
  clean trajectory and blend a fraction of the way there.

Two build-time-only optimizations, both provably exact (pure functions of
already-fixed inputs, called identically every time in the reference code):

1. **The VLM cache's per-call ``.expand(batch, -1, -1, -1)`` and the
   rotary ``cos``/``sin`` are each computed once, not once per layer per
   step.** The reference code recomputes both on every
   ``predict_endpoint`` call (once per Euler step) and, for the cache
   expand, again inside every layer -- but neither depends on the step
   index, the layer index, or the evolving waypoints, so recomputing them
   is pure duplicated work.
2. **The time embedding is precomputed in ``numpy``, not built as graph
   ops.** ``SinusoidalTimeEmbedding`` has no learned parameters and its
   input, the Euler step's flow-matching time, is a python float already
   fixed at graph-*build* time once ``num_steps`` is chosen (unlike the
   navigation-command/ego-status conditioning, which are genuine per-call
   graph inputs and so stay as graph ops all the way through their own
   ``nav_mlp``/``ego_mlp``). Only the subsequent ``time_mlp`` -- which does
   have learned weights -- is built as graph ops.

Scope, narrower than ``QwenDriveForPlanning.generate_trajectory``:

* **The VLM prefill is not part of this graph.** ``scene_key_i``/
  ``scene_value_i`` (the post-rotary keys/values of the VLM's
  ``full_attention`` layers, one pair per ``num_hidden_layers //
  layers_per_kv`` cache the expert reads) and ``position_anchor`` (the
  M-RoPE position of the prefix's last token) are graph *inputs* --
  genuinely data-dependent on the actual prompt/scene of a specific call,
  unlike this module family's usual build-time-constant-if-possible
  quantities. Producing them is :mod:`onnxsim.qwen3_5_reconstruct`'s job
  (a separate graph); composing the two is a caller-side concern, exactly
  like the encoder/vision-tower split that module's own docstring
  describes.
* **Single scene per call** (batch dimension 1 for every input except the
  caller-chosen, static ``num_samples`` trajectory samples drawn from
  independent noise) -- matches how ``_plan_from_cache`` itself is always
  called (one ``DrivingScene`` at a time).
* **``num_steps`` is a caller-chosen, build-time-static unroll count**,
  like every other static dimension in this module family -- defaults to
  the checkpoint's own ``num_inference_steps``.
* **Output is the fully denormalized trajectory** (metres/radians, ego
  frame), i.e. this graph already applies ``denormalize_trajectory`` --
  unlike :mod:`onnxsim.qwen_drive_perception_reconstruct`'s heads, there is
  no genuinely variable-length post-processing step left to strip out here
  (``NMSFreeCoder``'s dynamic filtering has no analogue in this module).
* **The caller supplies raw standard-normal noise directly.** Multiplying
  by ``noise_init_std`` happens inside the graph; drawing the noise itself
  (seeded per-sample RNG, see ``QwenDriveForPlanning._initial_noise``) does
  not, matching this whole module family's convention that RNG stays the
  caller's concern.

The graph is built in C++ (``onnxsim/ported_qwen_drive_planning.cpp``,
registered as the ``reconstruct_qwen_drive_planning_expert`` pass, so the C
API, Rust and WASM bindings reach it too), the same way
:mod:`onnxsim.hf_reconstruct`'s and :mod:`onnxsim.qwen3_5_reconstruct`'s
builders are: this module reads the checkpoint directory, hands the pass the
config plus a data-less manifest of the checkpoint's tensors, and reads
exactly the tensors the built graph declares.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import onnx

from onnxsim.gguf_reconstruct import UnsupportedArchitectureError
from onnxsim.hf_reconstruct import (
    _index_safetensors_checkpoint,
    _run_reconstruct_pass,
    read_hf_config,
)

_SUPPORTED_MODEL_TYPE = "qwen_drive_planning_expert"


def reconstruct_qwen_drive_planning_expert(
    hf_dir: str,
    num_samples: int,
    num_steps: Optional[int] = None,
) -> onnx.ModelProto:
    """Builds the planning expert's flow-matching sampler as one ONNX graph,
    from a ``qwen_drive_planning_expert`` checkpoint directory.

    :param hf_dir: checkpoint directory (``config.json`` + safetensors). The
            weight keys are the ``PlanningExpert`` module's own
            (``planning_expert.``-unprefixed) state-dict keys -- the
            ``planning_expert.`` prefix is also tried per key, matching
            ``QwenDriveForPlanning.load_planner``'s own prefix-stripping.
    :param num_samples: static number of independently-noised trajectory
            samples to draw per call (``generate_trajectory``'s own
            ``num_samples``).
    :param num_steps: static Euler-integration step count; defaults to the
            checkpoint's own ``num_inference_steps``.
    :returns: the constructed, hydrated model.

            Inputs: ``scene_key_i``/``scene_value_i`` for
            ``i in range(num_hidden_layers // layers_per_kv)``
            (``float32[1, prefix_len, num_key_value_heads, head_dim]``,
            ``prefix_len`` a dynamic axis -- the VLM's post-rotary cached
            keys/values for its ``full_attention`` layers),
            ``position_anchor`` (``int64[3, 1]``, the M-RoPE position of the
            prefix's last token), ``history``
            (``float32[1, num_history_points, trajectory_point_dim]``),
            ``history_velocity``/``history_acceleration``
            (``float32[1, num_history_points, history_dynamics_dim]``),
            ``nav_command`` (``int64[1]``), ``ego_status``
            (``float32[1, ego_status_dim]``), ``noise``
            (``float32[num_samples, num_future_points,
            trajectory_point_dim]``, raw standard-normal draws).

            Output: ``trajectories``
            (``float32[num_samples, num_future_points,
            trajectory_point_dim]``, metres/radians, ego frame).
    """
    config = read_hf_config(hf_dir)
    if config.get("model_type") != _SUPPORTED_MODEL_TYPE:
        raise UnsupportedArchitectureError(
            f"model_type={config.get('model_type')!r}, expected {_SUPPORTED_MODEL_TYPE!r}"
        )
    entries = _index_safetensors_checkpoint(hf_dir)
    options: Dict[str, Any] = {"num_samples": int(num_samples)}
    if num_steps is not None:
        options["num_steps"] = int(num_steps)
    try:
        return _run_reconstruct_pass(
            "reconstruct_qwen_drive_planning_expert", config, entries, **options
        )
    except ValueError as e:
        # The C++ builder prefixes the cases the pure-Python builder raised
        # ZeroDivisionError / IndexError for with that exception's name.
        msg = str(e)
        for exc in (ZeroDivisionError, IndexError):
            prefix = f"{exc.__name__}: "
            if msg.startswith(prefix):
                raise exc(msg[len(prefix) :]) from None
        raise
