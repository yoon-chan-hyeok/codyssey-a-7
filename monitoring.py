import json
import math
from collections import deque
from statistics import fmean
from threading import Lock

LOG_LOCK = Lock()


def append_decision(path, record):
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with LOG_LOCK, path.open("a", encoding="utf-8") as stream:
        stream.write(line)


def recent_inputs(path, feature_names, window):
    recent = deque(maxlen=window)
    with LOG_LOCK:
        try:
            stream = path.open(encoding="utf-8")
        except FileNotFoundError:
            return recent
        with stream:
            for line in stream:
                try:
                    inputs = json.loads(line)["input"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
                if (
                    isinstance(inputs, dict) and inputs.keys() == feature_names
                    and all(type(value) in (int, float) and math.isfinite(value) for value in inputs.values())
                ):
                    recent.append(inputs)
    return recent


def summarize_drift(path, reference, window, limit):
    recent = recent_inputs(path, reference.keys(), window)
    features, flagged_features = [], []
    if recent:
        for name, stats in reference.items():
            train_mean, train_std = stats["mean"], stats["std"]
            recent_mean = fmean(inputs[name] for inputs in recent)
            difference = recent_mean - train_mean
            if train_std == 0:
                flagged = not math.isclose(difference, 0.0, rel_tol=0.0, abs_tol=1e-12)
                shift = None if flagged else 0.0
            else:
                shift = difference / train_std
                flagged = abs(shift) > limit
            features.append({
                "feature": name, "train_mean": train_mean, "recent_mean": recent_mean,
                "drift": shift, "flagged": flagged,
            })
            if flagged:
                flagged_features.append(name)
    return {"checked_requests": len(recent), "features": features, "flagged_features": flagged_features}
