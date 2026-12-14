"""Check live text predictor output against its probability vector."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import get_registry


SENTENCES = [
    "i am not happy", "i am so happy today", "i feel very sad and alone",
    "i am angry about this", "i am afraid of the storm", "i love my family",
    "that was a huge surprise", "i feel calm", "happy", "sad",
    "not sad but happy", "i do not love this", "i am worried and scared",
    "today was wonderful and exciting", "i miss my friends so much",
    "this is frustrating and unfair", "wow i did not expect that",
    "i feel okay", "i am very happy " * 40,
    "i feel sad and alone " * 40,
]


def main():
    class_map = json.loads(Path("saved_models/preprocessors/text/class_map.json").read_text(encoding="utf-8"))
    expected = [class_map[str(i)] for i in range(len(class_map))]
    registry = get_registry()
    checked = 0
    for model in ("enhanced_bilstm", "bilstm"):
        predictor = registry.get(model)
        if list(predictor.classes) != expected:
            raise AssertionError(f"{model}: classes {predictor.classes} != class_map {expected}")
        for sentence in SENTENCES:
            result = registry.predict(model, sentence, explain=False)
            probabilities = result["probabilities"]
            top = max(probabilities, key=probabilities.get)
            assert result["prediction"] == top, (model, sentence, result)
            assert abs(result["confidence"] - probabilities[result["prediction"]]) < 1e-6, (model, sentence, result)
            assert abs(sum(probabilities.values()) - 1) < 1e-5, (model, sentence, result)
            checked += 1
    print(f"PASS: {checked} predictions; class order: {expected}")


if __name__ == "__main__":
    main()
