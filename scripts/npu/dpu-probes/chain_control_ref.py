"""Control: run unmodified compiler-made blobs (one single conv, one two-conv chain) on the NPU against numpy."""
import tempfile

import chain_verify as V
import numpy as np
from check_field_names import compile_conv
from verify_retarget import numpy_conv


def main():
    work = tempfile.mkdtemp(prefix="chain_ref_")
    w = V.new_weights((16, 32, 48), (3, 3), 0)
    x = np.random.default_rng(3).standard_normal((1, 16, 32, 32)).astype(np.float16)
    one = compile_conv(work, "one", 16, 32, 32, 32, 3, 3, (1, 1, 1, 1), (1, 1), w[0])[0]
    two = V.compile_chain(work, "two", (16, 32, 48), (3, 3), 32, 32, (1, 1), w, (None, None), (False, False))
    first = numpy_conv(x[0].astype(np.float64), w[0].astype(np.float64))
    for name, blob, expect in (("single", one, first), ("chain", two, numpy_conv(first.astype(np.float16).astype(np.float64),
                                                                                 w[1].astype(np.float64)))):
        got = V.infer(work, open(blob, "rb").read(), x).reshape(expect.shape)
        err = np.abs(got - expect).max() / np.abs(expect).max()
        print("control %s (compiler blob, unmodified): err %.1e %s" % (name, err, "OK" if err < 5e-3 else "FAIL"), flush=True)


if __name__ == "__main__":
    main()
