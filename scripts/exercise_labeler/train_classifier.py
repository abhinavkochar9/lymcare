"""
Train + validate the pose-only 6-class exercise classifier on the 180 labeled
patient trials (30 patients x 6 exercises). Honest evaluation is
leave-one-SUBJECT-out (a patient never appears in both train and test), so the
reported accuracy reflects generalization to unseen people - which is what we
need before trusting it on the healthy cohort.

Trains only on POSE features (see features.py) so the model transfers to the
healthy RAW VIDEO (which has no EMG).

Outputs (revision/results/exercise_labeler/):
  loso_report.txt        - per-class precision/recall/F1, overall accuracy
  confusion_matrix.csv   - LOSO confusion matrix
  confusion_matrix.png   - same, as a figure
  feature_importance.csv - RF importances (final model)
  exercise_classifier.joblib - final model trained on ALL labeled data
  summary.md             - reviewer-style summary

Run: /opt/conda/bin/python revision/scripts/exercise_labeler/train_classifier.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import trial_features, JOINTS

ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
PT = os.path.join(ROOT, "data/Patient_Temporal")
OUT = os.path.join(ROOT, "revision/results/exercise_labeler")
os.makedirs(OUT, exist_ok=True)
SEED = 42
EXERCISES = ["ClaspAndSpread", "DeepBreathing", "HorizontalPumping",
             "OverheadPumping", "PushdownPumping", "ShoulderRoll"]


def load_trial(trial_dir):
    """Read the 6 joint CSVs -> channels dict of (x, y). Returns None if incomplete."""
    ch = {}
    for j in JOINTS:
        f = os.path.join(trial_dir, f"{j}.csv")
        if not os.path.exists(f):
            return None
        df = pd.read_csv(f)
        ch[j] = (df.iloc[:, 0].values, df.iloc[:, 1].values)  # X, Y (ignore EMG cols)
    return ch


def build_dataset():
    X, y, groups, names = [], [], [], None
    patients = sorted(d for d in os.listdir(PT) if d.startswith("TOLFB"))
    for p in patients:
        for ex in EXERCISES:
            td = os.path.join(PT, p, ex)
            if not os.path.isdir(td):
                continue
            ch = load_trial(td)
            if ch is None:
                continue
            fv, names = trial_features(ch)
            if not np.all(np.isfinite(fv)):
                fv = np.nan_to_num(fv)
            X.append(fv); y.append(ex); groups.append(p)
    return np.array(X), np.array(y), np.array(groups), names


def main():
    X, y, groups, names = build_dataset()
    print(f"[data] {X.shape[0]} trials, {X.shape[1]} pose features, "
          f"{len(set(groups))} patients, {len(set(y))} classes")

    # ---- leave-one-subject-out validation ----
    logo = LeaveOneGroupOut()
    y_true, y_pred = [], []
    for tr, te in logo.split(X, y, groups):
        clf = RandomForestClassifier(n_estimators=400, random_state=SEED,
                                     class_weight="balanced", n_jobs=-1)
        clf.fit(X[tr], y[tr])
        y_pred.extend(clf.predict(X[te])); y_true.extend(y[te])
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    rep = classification_report(y_true, y_pred, labels=EXERCISES, digits=3)
    print(f"\n[LOSO] accuracy={acc:.3f}  macro-F1={macro_f1:.3f}\n{rep}")
    with open(os.path.join(OUT, "loso_report.txt"), "w") as f:
        f.write(f"LOSO accuracy={acc:.4f}  macro-F1={macro_f1:.4f}\n\n{rep}\n")

    cm = confusion_matrix(y_true, y_pred, labels=EXERCISES)
    pd.DataFrame(cm, index=EXERCISES, columns=EXERCISES).to_csv(
        os.path.join(OUT, "confusion_matrix.csv"))

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6)); ax.set_xticklabels(EXERCISES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(6)); ax.set_yticklabels(EXERCISES, fontsize=8)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Exercise classifier - LOSO confusion (acc={acc:.2f})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # ---- final model on ALL labeled data (for inference on healthy videos) ----
    final = RandomForestClassifier(n_estimators=600, random_state=SEED,
                                   class_weight="balanced", n_jobs=-1)
    final.fit(X, y)
    joblib.dump({"model": final, "feature_names": names, "classes": EXERCISES},
                os.path.join(OUT, "exercise_classifier.joblib"))
    imp = pd.DataFrame({"feature": names, "importance": final.feature_importances_}
                       ).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)
    print(f"\n[top features]\n{imp.head(10).to_string(index=False)}")

    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(f"""# Exercise classifier (pose-only) - summary

**Purpose.** Auto-label the mislabeled healthy-participant videos by exercise,
using the 180 labeled patient trials as training data. Pose-only features so the
model transfers to raw video (no EMG at inference).

**Method.** 6 upper-limb joints (L/R shoulder/elbow/wrist) x (X,Y), normalized to
be translation/scale invariant (center on shoulder midpoint, scale by shoulder
width). {X.shape[1]} interpretable features (per-joint ROM, vertical fraction,
path length, rep-rate, elbow flexion ROM, arm-elevation ROM, L-R symmetry).
RandomForest (400 trees). Validation = leave-one-subject-out over
{len(set(groups))} patients.

**Sample.** {X.shape[0]} trials, {len(set(groups))} patients, 6 classes.

**Result.** LOSO accuracy = **{acc:.3f}**, macro-F1 = **{macro_f1:.3f}**. See
confusion_matrix.png for which exercises get confused.

**Use on healthy data.** Run MediaPipe on each healthy video -> same 6 joints ->
`trial_features()` -> `exercise_classifier.joblib`. Keep `predict_proba` max as a
CONFIDENCE; route low-confidence files to human review rather than auto-filing.

**Limitation.** Trained on breast-cancer survivors; healthy movement may differ
slightly (larger ROM). Confidence-gating + spot-checking mitigates. This labels
exercise TYPE only - it does not assess movement quality.
""")
    print(f"\n[saved] -> {OUT}")


if __name__ == "__main__":
    main()
