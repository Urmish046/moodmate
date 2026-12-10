CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def domain_metrics(res):
    """res = compute_metrics(...) ka output."""
    pc, cm = res["per_class"], res["confusion_matrix"]
    f, s = CLASSES.index("fear"), CLASSES.index("surprise")
    neg = ["angry", "disgust", "fear", "sad"]
    return {
        "hard_class_recall": (pc["fear"]["recall"] + pc["disgust"]["recall"]) / 2,
        "negative_emotion_recall": sum(pc[c]["recall"] for c in neg) / len(neg),
        "fear_surprise_confusion": (cm[f][s] + cm[s][f]) / max(sum(cm[f]) + sum(cm[s]), 1),
        "fear_f1": pc["fear"]["f1"],
        "disgust_recall": pc["disgust"]["recall"],
    }
