# Authors: The africlimate AI team
# SPDX-License-Identifier: MIT

"""The YAML defaults must stay byte-for-byte equal to the in-code defaults (no silent divergence)."""

import pytest

from airwie import config as c
from airwie.blocking_tracker import DEFAULT_BLOCK_CFG
from airwie.tc_tracker import DEFAULT_CFG


def test_packaged_yaml_matches_code_defaults():
    conf = c.load_config()                        # packaged configs/default.yaml
    assert conf.get("_source", "").endswith("default.yaml")
    assert c.tc_cfg_from(conf) == DEFAULT_CFG
    assert c.block_cfg_from(conf) == DEFAULT_BLOCK_CFG


def test_sections_present():
    conf = c.load_config()
    for sec in ("detection", "blocking", "steering", "compound", "validation", "exclusion"):
        assert sec in conf, f"missing config section {sec}"
    assert tuple(conf["blocking"]["clim_years"]) == (1991, 2020)


def test_fallback_without_file():
    conf = c.load_config("/no/such/config.yaml")   # falls back to in-code defaults
    assert c.tc_cfg_from(conf) == DEFAULT_CFG
    assert c.block_cfg_from(conf) == DEFAULT_BLOCK_CFG


def test_provenance_written(tmp_path):
    conf = c.load_config()
    p = c.record_provenance(conf, tmp_path, extra=dict(experiment="unit-test"))
    import yaml
    with open(p) as fh:
        prov = yaml.safe_load(fh)
    assert prov["_provenance"]["experiment"] == "unit-test"
    assert "numpy_version" in prov["_provenance"]
    assert "utc_time" in prov["_provenance"]


def test_band_lat_is_tuple():
    conf = c.load_config()
    assert isinstance(c.block_cfg_from(conf)["band_lat"], tuple)
