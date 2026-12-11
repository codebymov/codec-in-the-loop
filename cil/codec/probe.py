"""Capability probe: drop grid cells the encoder rejects, and say why."""

from __future__ import annotations

from collections.abc import Callable

from cil.codec.spec import EncodeSpec


def probe_specs(
    specs: list[EncodeSpec], probe: Callable[[EncodeSpec], str | None]
) -> tuple[list[EncodeSpec], list[dict]]:
    """Split ``specs`` into supported ones and a log of dropped ones.

    Support does not depend on the bitrate, so one probe is run per distinct
    (codec, preset, tune, rate control, GOP, chroma, resolution). A constant
    QP can be out of range on its own, so every QP is probed.
    """
    verdicts: dict[tuple, str | None] = {}
    kept, dropped = [], []
    for spec in specs:
        k = (
            spec.codec,
            spec.preset,
            spec.tune,
            spec.rate_control,
            spec.gop_type,
            spec.gop_length,
            spec.b_frames,
            spec.chroma,
            spec.width,
            spec.height,
            spec.qp,
        )
        if k not in verdicts:
            verdicts[k] = probe(spec)
        if verdicts[k] is None:
            kept.append(spec)
        else:
            dropped.append({"cell": spec.key, "reason": verdicts[k]})
    return kept, dropped
