"""Run an int8 conv on retargeted blobs when no single blob can be made (the compiler split the template itself, or the conv
does not fit on chip): split the output channels into equal groups, one blob each, and concatenate on the host. Every output
channel is computed and requantized on its own, so the result is that of the unsplit conv. Heights and widths whose product
is not a multiple of 16 are padded as in int8_pad.py.

Used by int8_resnet_cover.py.
"""
import subprocess

import int8_common as Q
import int8_pad as P
import int8_retarget as R
import numpy as np

GROUPS = (1, 2, 4, 8, 16, 32)


def channels(q, lo, hi):
    """The quantization of output channels lo..hi."""
    part = dict(q, weights=q["weights"][lo:hi], w_scale=q["w_scale"][lo:hi])
    if q.get("bias") is not None:
        part["bias"] = q["bias"][lo:hi]
    return part


class Conv:
    """Blobs for one conv. `groups` blobs of cout / groups channels each, run at the shape `at`. `template_q` is the
    quantization the templates are compiled with (default `q`); give dense random weights there when `q`'s are sparse
    enough for the compiler to store them compressed."""

    def __init__(self, work, name, layouts, cin, cout, k, h, w, stride, q, relu=False, template_q=None):
        self.shape, self.stride, self.zp = (h, w), stride, int(q["x_zp"])
        self.at = (h, w) if h * w % 16 == 0 else P.padded_shape(h, w, stride)
        refusal = None
        for groups in GROUPS:
            per = cout // groups
            if cout % groups or per % 16:
                break
            try:
                parts = len(R.first_task(*self.at)[1])
                template = Q.compile_qconv(work, "%s_g%d" % (name, groups), cin, per, *P.TEMPLATE_SIZE[parts], k,
                                           channels(template_q or q, 0, per))
                self.blobs = [R.retarget(template, *self.at, layouts, stride, channels(q, g * per, (g + 1) * per), relu)
                              for g in range(groups)]
                self.groups, self.per = groups, per
                return
            except (ValueError, subprocess.CalledProcessError) as e:
                refusal = e
        raise ValueError(str(refusal).split(":")[0] if refusal else "channels not a multiple of 16")

    def run(self, infer, x):
        """`infer(group, feed)` returns that blob's flat or shaped output for the uint8 input `feed`."""
        padded = self.at != self.shape
        feed = P.pad(x, *self.at, self.zp) if padded else x
        ph, pw = self.at
        outs = [np.asarray(infer(g, feed)).reshape(1, self.per, ph // self.stride, pw // self.stride) for g in range(self.groups)]
        if padded:
            outs = [P.crop(o, *self.shape, self.stride) for o in outs]
        return outs[0] if self.groups == 1 and not padded else np.concatenate(outs, axis=1)
