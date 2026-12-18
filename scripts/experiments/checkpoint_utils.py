"""Utilities for identifying legacy experiment checkpoints."""

import torch


def checkpoint_keys(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu")
    state_dict = payload.get("state_dict", payload)
    return list(state_dict.keys()), payload.get("hyper_parameters", {})


def detect_fusion_mode(checkpoint_path):
    keys, hyper_parameters = checkpoint_keys(checkpoint_path)
    configured = hyper_parameters.get("fusion_mode")
    if configured:
        return configured

    def contains(fragment):
        return any(fragment in key for key in keys)

    has_fab = contains(".FAB.")
    has_cfi = contains(".cfi.")
    has_fag = contains(".fag.")
    has_spfg = contains(".spfg.")
    has_ccff = contains(".fusion.")

    if has_fab:
        return "mfh"
    if has_ccff and has_fag and has_spfg:
        return "ccff"
    if has_fag and has_spfg and not has_ccff:
        return "sum"
    if has_fag and not has_spfg:
        return "fag_only"
    if has_spfg and not has_fag:
        return "spfg_only"
    if not has_cfi and not has_fag and not has_spfg and not has_ccff:
        return "spatial_only"
    raise ValueError(
        "Unable to identify fusion mode from checkpoint keys: "
        "FAB={}, CFI={}, FAG={}, SPFG={}, CCFF={}".format(
            has_fab, has_cfi, has_fag, has_spfg, has_ccff
        )
    )


def describe_checkpoint(checkpoint_path):
    keys, hyper_parameters = checkpoint_keys(checkpoint_path)
    fragments = {
        "FAB": ".FAB.",
        "CFI": ".cfi.",
        "FAG": ".fag.",
        "SPFG": ".spfg.",
        "CCFF": ".fusion.",
    }
    return {
        "path": checkpoint_path,
        "detected_fusion_mode": detect_fusion_mode(checkpoint_path),
        "configured_fusion_mode": hyper_parameters.get("fusion_mode"),
        "modules": {
            name: any(fragment in key for key in keys)
            for name, fragment in fragments.items()
        },
        "state_dict_key_count": len(keys),
        "hyper_parameters": hyper_parameters,
    }
