"""Compare a real held-out single-split example against archived predictions."""
from pathlib import Path
import json
from predict import load_models, predict_ad

fixture = json.loads((Path(__file__).resolve().parent / "tests/reference_example.json").read_text())
result = predict_ad(load_models(), fixture["ad"])
for key in ("distilbert", "lightgbm", "ensemble"):
    expected = fixture["expected"][key]
    actual = result[key + "_score"]
    print(f"{key}: actual={actual:.8f}, expected={expected:.8f}")
    assert abs(actual - expected) < 0.002, f"Score mismatch: {key}"
assert result["is_fake"] == fixture["expected_flag"]
print("Smoke test passed")
