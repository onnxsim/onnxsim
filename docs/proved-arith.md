# Proved arithmetic: sizes, accumulators, loops, memory, views and graphs

Some of onnxsim's arithmetic is machine-checked, and the checked definitions are the code that runs. They are
written and proved in Lean 4 in nfcxx's `lean/Arith`, compiled to C by nfcxx, and linked in from
`third_party/proved_autograd` together with the [proved gradients](proved-grad.md).

## Symbolic sizes

`SymExpr` (`onnxsim/sym_expr.h`) is a polynomial in the sizes a model leaves open, such as `512*batch*seq + 8`. Shape
inference, the folding of reshape and transpose chains, model metrics and memory planning compute with it. Proved, for
**every value of the sizes**:

| Function | What holds |
|---|---|
| `+`, `-`, `*` | the value of the result is the sum, difference or product of the values |
| `TryExactDivide(a, b)` | an answer `q` satisfies `q * b = a` |
| `TryEqual(a, b)` | "equal" means equal in every run, "different" means different in every run |
| `ProvablyNonNegative(a)`, `TryCompare(a, b)` | an answer holds in every run whose sizes are at least 1 |

The last three may answer "unknown". That they answer whenever an answer exists is not claimed.

A coefficient that does not fit 64 bits used to wrap around. Now `+`, `-` and `*` throw `std::overflow_error`, shape
inference leaves the size unknown. The questions are answered on integers of any size.

## Integer accumulators

An integer matrix product or convolution sums `b + Σ w_k·d_k` in a 32-bit word that wraps around.
`onnxsim.proved_arith` (used by `onnxsim.quant_int_verify`) answers for sums of **any length**:

- `accumulator_ranges`: the least and greatest value over all activations in a box, both reached, and whether the word
  can wrap. The answer is exact in both directions: "fits" is true exactly when the wrapping machine is right for every
  activation. Wrapping in the middle of a sum does not matter, which is proved too.
- `padded_accumulator_ranges`: the same for a convolution's window over its padding.
- `dynamic_accumulator_ranges`: the same for a zero point chosen at run time.
- `max_safe_depth`, and `MaxSafeInt32Depth()` in C++: the longest sum that cannot wrap whatever the weights are. For
  int8 weights within ±127 and uint8 activations it is 66311, the limit the dynamic quantization passes apply.

## Rescaling an accumulator

A `QLinearMatMul` or `QLinearConv` turns its accumulator into the output type with 32-bit floats:
`clamp(rint(fl(fl(acc) * m32)) + zero_point)`. What is meant is the same with the exact multiplier `sa * sb / sy` and no
rounding on the way. `requant_comparison` finds **every** accumulator of a range where the two outputs differ
(`differ_iff`), and says whether any output is off by more than one step (`within_one_iff`). Both answers are exact.
`quant_int_verify` reports them as `requant-bit-exact` and `requant-1lsb`.

`product_relative_error` bounds the error of `Cast<float>(acc) * (Xs * Ws)`, the last step of a dynamically quantized
layer (`product_error`).

The rounding of a float is part of the proof, not assumed: the result has 24 bits, no number of 24 bits is nearer, and
of two that are equally near it is the even one (`fl_float`, `fl_nearest`, `fl_even`). Exponents have no limits in the
model, so a multiplier outside 2^-64 to 2^64 is refused; within, no product leaves the normal floats.

## Two graphs that compute the same

`onnxsim.certify` starts by numbering the tensors of both models, so that equal numbers mean "computed the same way".
Everything it reports as `proved-structural` rests on that. The numbering itself is found by Python. `same_computation`
then checks it, and `same_value` says what that gives: two tensors of one number are equal, for every input and
whatever the operators do. That covers what a simplifier does to a graph without computing anything: merging equal nodes
and initializers, removing unused nodes and `Identity`, reordering and renaming.

An operator is a number too, and choosing it is not proved. It stands for the operator, the version of its definition,
the attributes, which inputs are present, the output, and for a random operator which draw of the model it is.
Constants are compared by a SHA-256 of their bytes. An operator that onnx does not know is taken to be deterministic.

## How far apart two models can be

Fusing a BatchNormalization, `Mul` or `Add` into the Conv before it, or `MatMul` and `Add` into a `Gemm`, computes new
weights and rounds them. The outputs then differ a little, and the layers after can make more of it. The rules in
`Reach.lean` carry two facts from operator to operator, for a tensor and its counterpart in the other model: the range
of its elements, if known, and the greatest difference. What each rule gives holds for **every input in the range**:

| Rule | Operators |
|---|---|
| `layer_holds`: `sum_k w_k * x_k + b`, then `y * s + t` for each channel, with other constants in the other model | Conv, MatMul, Gemm, BatchNormalization, `Add`, `Sub`, `Mul` with constants |
| `floorAt_holds`, `ceilAt_holds` | Relu, Clip |
| `add_holds`, `negate_holds` | Add, Sub, Sum, Neg |
| `max_holds`, `mean_holds` | MaxPool, AveragePool, their global forms, ReduceMax, ReduceMean |
| `gentle_holds`, for functions that never make a difference greater; that these do not is known, not proved here | Sigmoid, Softmax, Tanh, Softsign, Sin, Cos |
| `join_holds`: each element comes from one of the inputs | Concat, Where, padding; and one input alone: Reshape, Transpose, Slice, Gather, ... |

`certify` tries this before Z3. When the difference of an output is at most `atol` (`within_holds`), the verdict is
`proved-bound`. When it is more, nothing is decided, and the detail names the bound if no other step proves the output.
The size of the image does not matter, only the number of weights: about 6 microseconds each. The numbers are exact, or
rounded to the safe side after 160 binary places. The theorems hold in every ordered commutative ring that has the
integers and a half, such as the real numbers; the one about means also needs that dividing by a whole number keeps the
order.

**The bound grows with the depth.** A layer makes a difference greater by up to the sum of its weights' magnitudes. With
random weights and `x` in `[-1, 1]`, one, two, three and four blocks of Conv, BatchNormalization and Relu (8 channels)
give 3e-7, 1.5e-5, 4e-4 and 1e-2. So a fusion that rounds is proved to `1e-5` in the first two layers or so. One that
rounds nothing, as `MatMul` and `Add` into `Gemm`, is proved at any depth and needs no range.

Not proved is the Python that picks the rule for an operator (`_layer`, `_steps`): which weights belong to a channel,
which elements a window reads, and `scale / sqrt(var + eps)`, which is computed as a 64-bit float and taken from there.
`tests/test_certify.py` runs random networks with every operator above and compares. The bound is about real numbers,
like the rest of `certify`: the rounding of the runtime comes on top. `atol="certified"` adds that, and uses this bound.

### Equal within the tolerance, before and after an operator

Z3 may prove the inputs of an operator equal within the tolerance, `|a - b| <= atol + rtol * |b|`. That says nothing about
its outputs in general: a `MatMul` with weights of 10,000 makes the difference as much greater. `Close.lean` proves it for
the greatest and the least of some elements, for an `rtol` of at most 1 (`greatest_close`, `least_close`). So
`proved-congruence` goes through Relu, Clip, Max, Min, MaxPool, ReduceMax, ReduceMin, Neg and operators that only pick or
move elements. For any other operator the inputs must be exactly equal.

Before, `certify` took close inputs as enough for every operator, and could call a wrong model proved.
`scripts/certify_fuzz.py` searches for such wrong proofs: it runs `certify` on random networks and slightly wrong copies of
them, and evaluates the two wherever the answer is `proved`. It finds the old rule wrong within 100 cases.

### Rounding alone, at any depth

`Rounded.lean` compares one layer of each model on the **same input**, whatever it is. For a ratio `r`, `rounded` checks
that no weight, with the scales after it, is further from the original's than `r` times its magnitude, and the constant
added no further than `r` times the magnitudes of the numbers it is made of. Then (`rounded_holds`) the two outputs
differ by at most `r` times the sum of the magnitudes of all terms the original layer adds up.

`certify` gives the verdict `rounded` when an output is not proved, every operator on the way to it is the same in both
models, and this holds for each float32 layer whose constants differ, for an `r` of at most 16 roundings (`16 * 2^-24`).
A folded BatchNormalization gives about 3. No range is needed, and the depth does not matter, because nothing is carried
from layer to layer. For the same reason it does not bound the difference of the outputs, and is not counted as proved.

Not proved is that the operators are the same (`_Rounding` in `certify.py` walks both models), besides what is listed
above.

## Loops

`LoopTrips` (`onnxsim/counted_loop.h`) tells how many passes a `Loop` makes, for the pass that unrolls loops and for the
metrics. Proved (`trips_correct`): an answer `n` means the loop makes exactly `n` passes, in int64 arithmetic that wraps
around, **whatever the values are that could not be read**. "Unknown" is always allowed.

The proof found a wrong answer in the C++ that did this before. When both sides of the comparison grow alike (`a < b`,
both `+ 2^40` a pass), the loop was taken to run to its trip count, but `b` passes the end of int64 first and stops it.
Such a loop now has an answer only up to 2^20 passes.

## Memory plans

`PlaceInArena` (`onnxsim/arena.h`) gives the activation tensors of `plan_activation_memory` their places. Proved for
**every list of tensors and lifetimes**:

- two tensors that are alive at the same node have no byte in common, unless one is written over the other
  (`plan_apart`);
- that happens only to a tensor the caller named as a donor, of the same size, at the node that reads it last
  (`plan_handover`);
- every tensor has a place, within the arena (`plan_covers`, `plan_member`, `arena_bounds`).

That the arena is as small as possible is not claimed, and is not so: it is best fit, the largest first.

The lifetimes are the caller's to get right, and they were wrong for a tensor that the body of an `If`, `Loop` or `Scan`
reads without its being an input of that node: its place could be given away while it was still needed. Such reads now
count, here and in the peak memory footprint, which can be larger than before for models with control flow.

## Reshape and transpose chains

`FoldChain` (`onnxsim/view_lattice_core.h`, behind `fold_view_chains`) replaces a chain of Reshape, Transpose, Expand,
Slice and Identity by one operator. Proved (`fold_correct`): for **every value of the sizes** of at least 1, if the
chain runs, its result has the shape given, and element for element it is what the one Identity, Reshape or Transpose
makes of the input. "Irreducible" and "skipped" claim nothing. An axis that is sliced must have fewer than 2^62
elements.

## What is not proved

- The callers. In C++, the numbering of the symbols and the text of the request (`sym_expr.cpp`); in Python, adding up
  the positive and the negative weights of a channel (`proved_arith.py`); the parsing and printing on the Lean side.
- The reading of the model: which values of a loop are constants, sums or carried (`counted_loop.cpp`, `_loop_trips` in
  `model_info.py`); the lifetimes of tensors and which operators may work in place (`memory_planning.cpp`); the
  attributes of the operators in a chain (`ported_view_lattice.cpp`).
- Two plain numbers, and `x + 0` or `x * 1`, are computed in C++ without a call, with a check for overflow.
- That every edit onnxsim makes keeps the computation: `certify` looks at the result, for each model. What is neither
  structural nor within the bound above goes to its other steps (Z3, zonotopes), which are not machine-checked.
  For `proved-congruence`, the choice of the operators that keep close inputs close (`_keeps_close`) is not proved.
- The rest of `quant_int_verify`: which input reaches an accumulator; the model of saturating AVX2 kernels; and that the
  runtime sums and rescales the way described here at all. `tests/test_quant_int_verify.py` compares that with
  onnxruntime.
- The answers to short requests are kept and given again (`proved_arith.cpp`); that lookup is C++.
- nfcxx's compiler. Its output is compared with Lean's own compiler on fixed requests
  (nfcxx's `tests/lean-pathb/arith/run.sh`).

## Builds without the library

MSVC builds have no proved library. There the C++ in the `unproved` namespaces runs, which `sym_expr_proved_test` holds
to the proved code on 20,000 random pairs of polynomials and `proved_graph_test` on 40,000 loops, 4,000 memory plans and
20,000 chains (it also runs the loops and looks for tensors that overlap). `onnxsim.proved_arith` raises
`ProvedAutogradUnavailable`. One difference is allowed: after a Reshape that has to copy, the C++ gives up on more than
`max_elements` elements at every later step, the proved code only at the copy. And a question about symbolic sizes stays
"unknown" there when it needs more than 64 bits.

The pure-Python `fold_view_chains_py` is not proved. It is the reference the tests compare with.
