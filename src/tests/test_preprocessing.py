"""Unit tests for preprocessing: SCP superclass mapping, age cleaning, and patient-level splits."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    aggregate_superclasses,
    assign_splits,
    clean_ages,
    compute_lead_stats,
)


def test_aggregate_superclasses():
    scp_df = pd.DataFrame(
        {
            "diagnostic": [1.0, 1.0, 1.0, np.nan],
            "diagnostic_class": ["NORM", "MI", "STTC", np.nan],
        },
        index=["NORM", "IMI", "NDT", "SR"],
    )
    df = pd.DataFrame(
        {
            "scp_codes": [
                "{'NORM': 100.0, 'SR': 0.0}",
                "{'IMI': 80.0, 'NDT': 50.0}",
                "{'SR': 100.0}",
            ]
        }
    )
    out = aggregate_superclasses(df, scp_df)
    assert out.loc[0, "NORM"] == 1
    assert out.loc[0, "is_norm_only"] == 1
    assert out.loc[1, "MI"] == 1 and out.loc[1, "STTC"] == 1
    assert out.loc[1, "is_norm_only"] == 0
    assert out.loc[2, "has_diagnostic_superclass"] == 0


def test_clean_ages_drops_missing_and_caps_300():
    df = pd.DataFrame({"age": [45.0, np.nan, 300.0, 72.0]})
    cleaned, stats = clean_ages(df)
    assert len(cleaned) == 3
    assert stats["n_missing_age_dropped"] == 1
    assert stats["n_deidentified_age_300"] == 1
    assert cleaned["age_clean"].max() == 90.0
    assert int(cleaned["is_age_capped"].sum()) == 1


def test_assign_splits_detects_patient_leakage():
    df_ok = pd.DataFrame(
        {"patient_id": [1, 1, 2, 3], "strat_fold": [1, 2, 9, 10]}
    )
    out = assign_splits(df_ok)
    assert list(out["split"]) == ["train", "train", "val", "test"]

    df_leak = pd.DataFrame(
        {"patient_id": [1, 1, 2], "strat_fold": [1, 10, 9]}
    )
    with pytest.raises(ValueError, match="Patient leakage"):
        assign_splits(df_leak)


def test_compute_lead_stats_uses_train_only():
    rng = np.random.default_rng(0)
    sigs = rng.normal(0.0, 1.0, size=(10, 12, 100)).astype(np.float32)
    sigs[8:] += 100.0  # val/test shift should not affect train stats
    train_mask = np.array([True] * 8 + [False, False])
    mean, std = compute_lead_stats(sigs, train_mask)
    assert np.all(np.abs(mean) < 1.0)
    assert np.all((std > 0.5) & (std < 1.5))
