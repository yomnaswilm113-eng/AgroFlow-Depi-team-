"""Production dashboard smoke test; `pytest -q` runs this in CSV mode."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_runs_from_bundled_csvs():
    project_root = Path(__file__).resolve().parent
    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=90).run()
    assert not app.exception, "The production dashboard should render without MySQL credentials."
    assert any("AgroFlow" in str(title.value) for title in app.title)
    assert any("ML Intelligence" in str(tab.label) for tab in app.tabs)

    report = json.loads((project_root / "ml/artifacts/evaluation_report.json").read_text())
    model_name = report["selected_model_by_validation_f1_then_balanced_accuracy"]
    scores = report["held_out_test_metrics"][model_name]
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Held-out accuracy"] == f"{scores['accuracy']:.1%}"
    assert metrics["Balanced accuracy"] == f"{scores['balanced_accuracy']:.1%}"
    assert metrics["ROC AUC"] == f"{scores['roc_auc']:.3f}"
    assert metrics["Pump ON F1"] == f"{scores['f1_on']:.3f}"
    selected_caption = f"Validation-selected pump model: {model_name.replace('_', ' ').title()}"
    assert any(selected_caption in str(caption.value) for caption in app.caption)


if __name__ == "__main__":
    test_dashboard_runs_from_bundled_csvs()
    print("Dashboard smoke test passed.")
