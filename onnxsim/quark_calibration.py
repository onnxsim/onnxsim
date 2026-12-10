"""AMD Quark's histogram calibrators, reimplemented from their observable
behaviour: ``Entropy``, ``Distribution``, ``Percentile`` and
``LayerwisePercentile`` (what ``quark.onnx.CalibMethod`` selects).

They share one histogram *layout* -- which is what makes the scales agree with
Quark's to the bit rather than to binning accuracy:

- **signed** (``absolute=False``; Entropy, Distribution, asymmetric
  Percentile): the first batch builds ``num_bins`` bins over ``[-t, t]``,
  ``t = max(|min|, |max|)`` of that batch; a later batch with a larger ``t'``
  grows the histogram by ``h`` whole bins of the same width on *each* side
  (``h = (t' - t) // stride + 1``), so the bin count -- and hence the entropy
  search space -- depends on the data;
- **absolute** (symmetric Percentile, the default): the first batch builds
  ``num_bins`` bins over ``[min|x|, max|x|]`` of that batch, later batches that
  exceed it append bins of that width on the right. Values below the first
  batch's smallest magnitude are dropped, as in Quark.

float32 data, float32 edges and the same ``numpy.histogram`` arithmetic: the
computation is done in the dtypes Quark uses so a tie or a bin edge falls the
same way.

The histogram arithmetic and the range searches run in C++ (the
``quark_histogram_update`` / ``quark_histogram_range`` passes of
``onnxsim/ported_quark_calib.cpp``, which reproduce numpy's evaluation
bit for bit); this module keeps the Python API and the histogram state.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from onnxsim.passes import run_pass

__all__ = ["QuarkHistogram", "lwp_select"]

_F32 = np.float32


def _as_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr).ravel()
    return a if a.dtype in (np.float32, np.float16) else a.astype(np.float32)


class QuarkHistogram:
    """One tensor's histogram in Quark's layout (see the module docstring)."""

    #: batches are streamed into the C++ histogram in groups of up to this
    #: many values (one pass call per group rather than per batch)
    flush_elements = 1 << 22

    def __init__(self, num_bins: int, absolute: bool):
        self.num_bins = num_bins
        self.absolute = absolute
        self._hist: Optional[np.ndarray] = None
        self._edges: Optional[np.ndarray] = None
        self._rmin = _F32(0)
        self._rmax = _F32(0)
        self._threshold = _F32(0)  # signed layout only
        self._pending: List[np.ndarray] = []
        self._pending_size = 0

    # -- state (pending batches are streamed in first) ------------------------------

    def _flush(self) -> None:
        if not self._pending:
            return
        pending, self._pending, self._pending_size = self._pending, [], 0
        try:
            self._update(pending)
        except ValueError:
            # one batch numpy would have rejected: apply the others one at a
            # time, as separate add() calls would have, then raise
            error: Optional[ValueError] = None
            for data in pending:
                try:
                    self._update([data])
                except ValueError as e:
                    error = error or e
            if error is not None:
                raise error

    def _update(self, pending: List[np.ndarray]) -> None:
        batches: List[Dict[str, np.ndarray]] = [{"data": d} for d in pending]
        state, options = self._state()
        batches[0].update(state)
        info = run_pass(
            "quark_histogram_update",
            calibration_data=batches,
            num_bins=int(self.num_bins),
            **options,
        ).info
        self._hist = np.asarray(info["hist"], dtype=np.int64)
        self._edges = np.asarray(info["edges"], dtype=np.dtype(info["edges_dtype"]))
        self._rmin, self._rmax = _F32(info["rmin"]), _F32(info["rmax"])
        self._threshold = _F32(info["threshold"])

    @property
    def hist(self) -> Optional[np.ndarray]:
        self._flush()
        return self._hist

    @hist.setter
    def hist(self, value: Optional[np.ndarray]) -> None:
        self._flush()
        self._hist = value

    @property
    def edges(self) -> Optional[np.ndarray]:
        self._flush()
        return self._edges

    @edges.setter
    def edges(self, value: Optional[np.ndarray]) -> None:
        self._flush()
        self._edges = value

    @property
    def rmin(self) -> Any:
        self._flush()
        return self._rmin

    @rmin.setter
    def rmin(self, value: Any) -> None:
        self._flush()
        self._rmin = value

    @property
    def rmax(self) -> Any:
        self._flush()
        return self._rmax

    @rmax.setter
    def rmax(self, value: Any) -> None:
        self._flush()
        self._rmax = value

    @property
    def threshold(self) -> Any:
        self._flush()
        return self._threshold

    @threshold.setter
    def threshold(self, value: Any) -> None:
        self._flush()
        self._threshold = value

    def _state(self) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """The flushed state as the passes take it: ``hist`` / ``edges``
        tensors and ``absolute`` / ``rmin`` / ``rmax`` / ``threshold``."""
        batch: Dict[str, np.ndarray] = {}
        if self._hist is not None and self._edges is not None:
            batch["hist"] = np.asarray(self._hist, dtype=np.int64)
            batch["edges"] = self._edges
        options = {
            "absolute": bool(self.absolute),
            "rmin": float(self._rmin),
            "rmax": float(self._rmax),
            "threshold": float(self._threshold),
        }
        return batch, options

    def _range(self, **options: Any) -> Tuple[float, float]:
        self._flush()
        batch, state = self._state()
        info = run_pass(
            "quark_histogram_range", calibration_data=[batch], **state, **options
        ).info
        lo, hi = info["range"]
        return float(lo), float(hi)

    # -- collection ------------------------------------------------------------

    def add(self, arr: np.ndarray) -> None:
        data = _as_f32(arr)
        if not data.size:
            return
        self._check(data)
        self._pending.append(data.copy())
        self._pending_size += data.size
        if self._pending_size >= self.flush_elements:
            self._flush()

    def _check(self, data: np.ndarray) -> None:
        """Raise now for the data numpy rejects (non-finite ranges), as the
        original did inside ``add``; rarer failures surface when the batches
        are streamed in."""
        finite = np.isfinite(data)
        if finite.all():
            return
        nan = np.isnan(data)
        if not self.absolute:
            if nan.all():
                raise ValueError("supplied range of [nan, nan] is not finite")
            if (~finite & ~nan).any():
                raise ValueError("supplied range of [-inf, inf] is not finite")
            return
        first = self._hist is None and not self._pending
        if first:
            raise ValueError("autodetected range of [nan, nan] is not finite")
        if (~finite & ~nan).any():
            raise ValueError("Maximum allowed size exceeded")

    # -- ranges ----------------------------------------------------------------

    def percentile_range(
        self, percentile: float, symmetric: bool = True
    ) -> Tuple[float, float]:
        """Quark's ``compute_percentile``: ``(-e, e)`` at the first bin edge
        whose cumulative share reaches ``percentile`` (``symmetric``, on the
        absolute histogram), or the two one-sided cut edges (signed histogram),
        then clipped to the observed ``(min, max)``."""
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be in [0, 100]")
        assert self.hist is not None and self.edges is not None
        if symmetric != self.absolute:
            raise ValueError(
                "symmetric percentiles need the absolute histogram (and the "
                "asymmetric ones the signed histogram)"
            )
        return self._range(
            method="percentile", percentile=float(percentile), symmetric=symmetric
        )

    def distribution_range(self) -> Tuple[float, float]:
        """Quark's ``Distribution``: the histogram's own extent (the observed
        threshold rounded up to a whole bin), not clipped to ``(min, max)``."""
        assert self.edges is not None and not self.absolute
        return self._range(method="distribution")

    def entropy_range(self, num_quantized_bins: int = 128) -> Tuple[float, float]:
        """Quark's ``Entropy``: the symmetric window around the zero bin, at
        least ``num_quantized_bins`` wide, that minimises the KL divergence
        between the clipped histogram (outliers folded into the end bins) and
        its quantization to ``num_quantized_bins`` levels; then clipped to
        ``(min, max)``. With the default 128 bins and 128 quantized bins the
        window can only start as the whole range, so it is the histogram's
        growth over the batches that opens the search."""
        assert self.hist is not None and self.edges is not None and not self.absolute
        return self._range(method="entropy", num_quantized_bins=int(num_quantized_bins))

    # -- layerwise percentile helper ---------------------------------------------

    def centres_and_counts(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.hist is not None and self.edges is not None
        e = self.edges.astype(np.float64)
        return (e[:-1] + e[1:]) / 2, self.hist.astype(np.float64)


# -- LayerwisePercentile ------------------------------------------------------------

_QRANGES = {
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int16": (-32768, 32767),
    "uint16": (0, 65535),
}


def lwp_select(
    hist: QuarkHistogram,
    candidates: Sequence[float],
    dtype: str,
    metric: str = "mae",
    symmetric: bool = True,
) -> Tuple[float, float]:
    """Quark's ``LayerwisePercentile``: of the ``candidates`` percentiles, the
    range whose quantize-dequantize error on the histogram (bin centres
    weighted by counts) is smallest -- ``metric`` ``"mae"`` or ``"mse"``,
    ties to the first."""
    if metric not in ("mae", "mse"):
        raise ValueError(f"unknown lwp metric {metric!r}, expected 'mae' or 'mse'")
    _QRANGES[dtype]  # KeyError for an unknown dtype, as before
    cands: List[float] = [float(p) for p in candidates]
    for p in cands:
        if not 0 <= p <= 100:
            raise ValueError("percentile must be in [0, 100]")
    assert hist.hist is not None and hist.edges is not None
    if symmetric != hist.absolute:
        raise ValueError(
            "symmetric percentiles need the absolute histogram (and the "
            "asymmetric ones the signed histogram)"
        )
    return hist._range(
        method="layerwise_percentile",
        candidates=cands,
        dtype=dtype,
        metric=metric,
        symmetric=symmetric,
    )


def histograms_by_name(
    names: Sequence[str], num_bins: int, absolute: bool
) -> Dict[str, QuarkHistogram]:
    return {n: QuarkHistogram(num_bins, absolute) for n in names}
