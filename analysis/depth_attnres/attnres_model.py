"""Compatibility entry point re-exporting `pxd_bridge.attnres` for standalone analysis scripts."""

from pxd_bridge.attnres import (
    IRREP_LABELS,
    AttnResBridge,
    AttnResXBridge,
    EquivariantAttnResReadout,
    RMSNormNoBias,
    run_equivariance_and_stability_test,
    summarize_depth_attention,
)

__all__ = [
    "IRREP_LABELS",
    "RMSNormNoBias",
    "EquivariantAttnResReadout",
    "AttnResBridge",
    "AttnResXBridge",
    "summarize_depth_attention",
    "run_equivariance_and_stability_test",
]

if __name__ == "__main__":
    stats = run_equivariance_and_stability_test()
    print("AttnResBridge PASSED ALL O(3) + HIGH-SYMMETRY GRAD TESTS:", stats)
