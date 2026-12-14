"""Rule layer jo model ki prediction ke BAAD chalti hai (retraining nahi chahiye)."""
import re

LEXICON = {
    "joy": "happy glad excited good great cheerful pleased satisfied joyful delighted thrilled proud fine okay",
    "love": "loved loving romantic affectionate caring",
    "sadness": "sad upset depressed lonely hurt gloomy miserable unhappy heartbroken",
    "anger": "angry mad annoyed irritated furious frustrated",
    "fear": "scared afraid nervous worried terrified anxious scary",
}
WORD2EMO = {w: emo for emo, words in LEXICON.items() for w in words.split()}

NEGATORS = set("not never no dont didnt doesnt isnt wasnt arent werent aint hardly".split())
# sirf yeh words "not" aur emotion word ke darmiyan aa sakte hain
FILLERS = set("a an the at all very so too really that this feel feeling felt am is was "
              "been being bit quite even make makes made me more".split())
NOT_AN_EMOTION = {"hungry", "thirsty"}


def _clauses(text):
    text = text.lower().replace("’", "").replace("'", "")
    for part in re.split(r"[.,;!?]|\bbut\b|\band\b|\bbecause\b", text):
        yield re.findall(r"[a-z]+", part)


def _is_negated(tokens, i):
    between = []
    for j in range(i - 1, -1, -1):
        if tokens[j] in NEGATORS:
            # "never been so happy" ka matlab bohat happy hai
            return not (tokens[j] == "never" and {"so", "this", "more"} & set(between))
        if tokens[j] not in FILLERS:
            return False
        between.append(tokens[j])
    return False


def apply_rules(text, label, confidence, threshold=0.55):
    """label: model ka label, confidence: 0 se 1. Returns (final_label, reason)."""
    plain, negated, words = [], [], set()
    for tokens in _clauses(text):
        words.update(tokens)
        for i, tok in enumerate(tokens):
            if tok in WORD2EMO:
                (negated if _is_negated(tokens, i) else plain).append(WORD2EMO[tok])

    if negated:
        if plain:                      # "i am not sad, i am angry"
            return plain[-1], "negation rule"
        if negated[-1] in ("joy", "love"):
            return "sadness", "negation rule"
        return "neutral", "negation rule"  # "not sad" ka matlab happy nahi hota
    if not plain and words & NOT_AN_EMOTION:
        return "neutral", "non-emotion rule"
    if confidence < threshold:
        return "neutral", "low confidence"
    return label, "model"


if __name__ == "__main__":
    tests = [
        ("i am not happy", "joy", 1.0, "sadness"),
        ("i not sad", "sadness", 0.72, "neutral"),
        ("i am not happy with my result", "joy", 1.0, "sadness"),
        ("this was very scary i could not sleep tonight", "fear", 0.99, "fear"),
        ("I am hungry.", "fear", 0.37, "neutral"),
        ("I have never been so happy", "joy", 0.99, "joy"),
        ("i am not sad, i am angry", "sadness", 0.9, "anger"),
        ("I don't feel good", "joy", 0.99, "sadness"),
        ("I am very tired and exhausted, also my day was bad.", "sadness", 1.0, "sadness"),
    ]
    for text, label, conf, expected in tests:
        got, why = apply_rules(text, label, conf)
        print("OK  " if got == expected else "FAIL", repr(text), "->", got, f"({why})")
