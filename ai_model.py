import numpy as np
from sklearn.ensemble import RandomForestClassifier

# WHO STANDARD RANGES
STANDARDS = {
    "pH": {"safe": (6.5, 8.5), "moderate": (6.0, 9.0)},
    "turbidity": {"safe": (0, 5), "moderate": (0, 10)},
    "temperature": {"safe": (10, 25), "moderate": (5, 30)},
    "dissolved_oxygen": {"safe": (6, 14), "moderate": (4, 6)}
}


def rule_based_predict(ph, turbidity, temperature, do):
    scores = []
    reasons = []

    if STANDARDS["pH"]["safe"][0] <= ph <= STANDARDS["pH"]["safe"][1]:
        scores.append(2)
    elif STANDARDS["pH"]["moderate"][0] <= ph <= STANDARDS["pH"]["moderate"][1]:
        scores.append(1)
        reasons.append(f"pH {ph} is slightly outside ideal range")
    else:
        scores.append(0)
        reasons.append(f"pH {ph} is dangerously acidic/alkaline")

    if turbidity <= STANDARDS["turbidity"]["safe"][1]:
        scores.append(2)
    elif turbidity <= STANDARDS["turbidity"]["moderate"][1]:
        scores.append(1)
        reasons.append(f"Turbidity {turbidity} NTU is high")
    else:
        scores.append(0)
        reasons.append(f"Turbidity {turbidity} NTU is unsafe")

    if STANDARDS["temperature"]["safe"][0] <= temperature <= STANDARDS["temperature"]["safe"][1]:
        scores.append(2)
    elif STANDARDS["temperature"]["moderate"][0] <= temperature <= STANDARDS["temperature"]["moderate"][1]:
        scores.append(1)
        reasons.append(f"Temperature {temperature}°C is outside ideal range")
    else:
        scores.append(0)
        reasons.append(f"Temperature {temperature}°C is unsafe")

    if do >= STANDARDS["dissolved_oxygen"]["safe"][0]:
        scores.append(2)
    elif do >= STANDARDS["dissolved_oxygen"]["moderate"][0]:
        scores.append(1)
        reasons.append(f"Dissolved oxygen {do} mg/L is low")
    else:
        scores.append(0)
        reasons.append(f"Dissolved oxygen {do} mg/L is critically low")

    avg = sum(scores) / len(scores)

    if avg >= 1.75:
        return "Safe", avg, reasons if reasons else ["All parameters within WHO standards ✅"]
    elif avg >= 1.0:
        return "Moderate", avg, reasons
    else:
        return "Unsafe", avg, reasons


def build_ml_model():
    np.random.seed(42)
    X, y = [], []
    for _ in range(500):
        ph = round(np.random.uniform(4, 11), 2)
        turb = round(np.random.uniform(0, 20), 2)
        temp = round(np.random.uniform(0, 40), 2)
        do = round(np.random.uniform(1, 14), 2)
        label, _, _ = rule_based_predict(ph, turb, temp, do)
        X.append([ph, turb, temp, do])
        y.append(label)
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model


ML_MODEL = build_ml_model()


def ml_predict(ph, turbidity, temperature, do):
    sample = np.array([[ph, turbidity, temperature, do]])
    return ML_MODEL.predict(sample)[0]