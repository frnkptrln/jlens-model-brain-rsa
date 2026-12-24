"""Rederive the released extension tables from the released participant contrasts."""

from pathlib import Path

import pandas as pd
import pytest

from jspace_fmri.extension import _group_summary
from jspace_fmri.rsa import benjamini_hochberg

RESULTS = Path(__file__).resolve().parents[1] / "results"
DELTA = "delta_jlens_minus_raw"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def assert_same(actual: pd.DataFrame, name: str, keys: list[str]) -> None:
    published = read(name)
    pd.testing.assert_frame_equal(
        actual[published.columns].sort_values(keys).reset_index(drop=True),
        published.sort_values(keys).reset_index(drop=True),
        check_exact=False,
        rtol=1e-9,
        atol=1e-12,
    )


@pytest.fixture(scope="module")
def cells() -> pd.DataFrame:
    """The 18 extension cells plus the six confirmatory raw-caption cells."""
    return pd.concat(
        [
            read("extension/extension_participant_contrasts.csv"),
            read("confirmatory/paired_contrasts.csv"),
        ]
    )


def test_18_cell_family_and_fdr():
    keys = ["roi", "prompt", "location"]
    group = _group_summary(read("extension/extension_participant_contrasts.csv"), keys, DELTA)
    group["p_signflip_fdr_18_cells"] = benjamini_hochberg(group["p_signflip_two_sided"].to_numpy())
    group["reject_fdr_0_05"] = group["p_signflip_fdr_18_cells"] < 0.05
    assert_same(group, "extension/extension_group_contrasts.csv", keys)


def test_layer_trajectory(cells):
    keys = ["subject", "prompt", "location"]
    subjects = cells.groupby(keys, as_index=False).agg(mean_delta=(DELTA, "mean"))
    assert_same(subjects, "extension/layer_trajectory_participants.csv", keys)
    keys = ["prompt", "location"]
    group = _group_summary(subjects, keys, "mean_delta")
    assert_same(group, "extension/layer_trajectory_group.csv", keys)


def test_prompt_moderation(cells):
    keys = ["subject", "roi", "location"]
    wide = cells.pivot(index=keys, columns="prompt", values=DELTA).reset_index()
    wide = wide.rename(columns={"raw": "delta_raw_prompt", "imagine": "delta_imagine_prompt"})
    wide["prompt_moderation"] = wide["delta_imagine_prompt"] - wide["delta_raw_prompt"]
    wide.columns.name = None
    assert_same(wide, "extension/prompt_moderation_participants.csv", keys)
    group = _group_summary(wide, ["roi", "location"], "prompt_moderation")
    assert_same(group, "extension/prompt_moderation_group.csv", ["roi", "location"])


def test_normalization_control():
    # The group table holds the change in the contrast, not the contrast without the norm.
    norm = read("extension/normalization_control_participants.csv")
    confirmatory = read("confirmatory/paired_contrasts.csv")
    merged = norm.merge(confirmatory, on=["subject", "roi", "location"], validate="one_to_one")
    assert len(merged) == len(norm) == 48
    assert merged["delta_final_norm"].to_numpy() == pytest.approx(merged[DELTA].to_numpy())
    change = "moderation_no_final_minus_final"
    difference = norm["delta_no_final_norm"] - norm["delta_final_norm"]
    assert norm[change].to_numpy() == pytest.approx(difference.to_numpy(), rel=1e-9, abs=1e-12)
    norm[change] = difference
    group = _group_summary(norm, ["roi", "location"], change)
    assert_same(group, "extension/normalization_control_group.csv", ["roi", "location"])
