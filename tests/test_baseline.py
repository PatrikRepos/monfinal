from unittest.mock import patch

import config
from baseline import main


def test_main_produces_metrics_file(tmp_path, sample_df):
    with (
        patch("baseline.load_all", return_value=(sample_df, sample_df, sample_df)),
        patch.object(config, "REPORTS_DIR", tmp_path),
    ):
        main()

    report = tmp_path / "baseline_metrics.json"
    assert report.exists()

    import json

    data = json.loads(report.read_text())
    assert "validation" in data
    assert "test" in data
    assert "accuracy" in data["test"]
