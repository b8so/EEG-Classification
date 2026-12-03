import os
import numpy as np
import mne
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from mne.decoding import CSP
from collections import Counter
from sklearn.metrics import confusion_matrix

# Optional: RuleFit import
try:
    from imodels import RuleFit
except Exception:
    RuleFit = None


# ================== Change directory ==================
os.chdir(r"path/to/BCICIV_2a_gdf")  # set this to your local dataset folder

# ================== Event IDs (4 classes) ==================
event_id = {
    '769': 1,  # Left hand
    '770': 2,  # Right hand
    '771': 3,  # Foot
    '772': 4   # Tongue
}

class_names = {1: 'Left Hand', 2: 'Right Hand', 3: 'Foot', 4: 'Tongue'}


# ================== RuleFit Feature Selector ==================
def select_top_csp_features_with_rulefit(X_train, y_train, k=4, random_state=42):
    n_feats = X_train.shape[1]
    feature_names = [f'csp_{i}' for i in range(n_feats)]

    if (RuleFit is not None) and (n_feats > 0):
        tg = RandomForestClassifier(n_estimators=200, max_depth=4, random_state=random_state)
        rf = RuleFit(rfmode='classification', tree_generator=tg, random_state=random_state)
        rf.fit(X_train, y_train, feature_names=feature_names)

        rules = rf.get_rules()
        if 'importance' in rules.columns:
            rules = rules[rules['importance'] > 0].copy()
            sort_key = 'importance'
        else:
            rules = rules[rules['coef'] != 0].copy()
            sort_key = 'coef'

        if 'type' in rules.columns:
            rules = rules[rules['type'] == 'linear'].copy()

        if 'feature' in rules.columns:
            rules = rules[rules['feature'].astype(str).str.startswith('csp_')].copy()
            rules = rules.sort_values(sort_key, ascending=False)
            top_feats = list(rules['feature'].head(k))
            idx = [int(f.split('_')[1]) for f in top_feats]
        else:
            idx = []

        if len(idx) < k:
            remaining = [i for i in range(n_feats) if i not in idx]
            if remaining:
                aux = RandomForestClassifier(n_estimators=300, random_state=random_state)
                aux.fit(X_train, y_train)
                order = np.argsort(aux.feature_importances_[remaining])[::-1]
                idx += [remaining[i] for i in order[:(k - len(idx))]]

        return idx[:k]

    aux = RandomForestClassifier(n_estimators=400, random_state=random_state).fit(X_train, y_train)
    return list(np.argsort(aux.feature_importances_)[::-1][:k])


# ================== Majority Voting (Level 2) ==================
def majorityVoting_secondLevel(class_level_votes):
    if not class_level_votes:
        return 0
    labels_only = [lab for lab, _ in class_level_votes]
    counts = Counter(labels_only)
    top = max(counts.values())
    finalists = [lab for lab, c in counts.items() if c == top]

    if len(finalists) == 1:
        return finalists[0]

    conf_totals = {lab: 0.0 for lab in finalists}
    for lab, conf in class_level_votes:
        if lab in conf_totals:
            conf_totals[lab] += conf
    return max(finalists, key=lambda lab: conf_totals[lab])


# ================== Confusion Matrix + Class Distribution ==================
def print_confusion_matrix(y_true, y_pred, subject_id):
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4])
    print(f"\n--- Confusion Matrix for Subject A{subject_id:02d} ---")
    print("True\\Pred  ", end="")
    for i in [1, 2, 3, 4]:
        print(f"{class_names[i][:10]:>12}", end="")
    print()

    for i, row in enumerate(cm):
        true_class = i + 1
        print(f"{class_names[true_class][:10]:>10}", end="  ")
        for val in row:
            print(f"{val:>12}", end="")
        print(f"  (Total: {sum(row)})")

    print("Predicted: ", end="")
    col_sums = cm.sum(axis=0)
    for val in col_sums:
        print(f"{val:>12}", end="")
    print()


def print_class_distribution(y_true, y_pred, subject_id):
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)

    print(f"\n--- Class Distribution for Subject A{subject_id:02d} ---")
    print(f"{'Class':<12} {'True Count':>12} {'Pred Count':>12} {'Difference':>12}")
    print("-" * 50)

    for class_id in [1, 2, 3, 4]:
        true_c = true_counts.get(class_id, 0)
        pred_c = pred_counts.get(class_id, 0)
        diff = pred_c - true_c
        sign = "+" if diff > 0 else ""
        print(f"{class_names[class_id]:<12} {true_c:>12} {pred_c:>12} {sign}{diff:>11}")


# ================== Train One-Class Models per Subject ==================
def train_subject(subject_id):
    print(f"\n{'=' * 70}")
    print(f"Processing Subject {subject_id}")
    print(f"{'=' * 70}")

    train_file = f'A{subject_id:02d}T.gdf'
    print(f"Loading training data: {train_file}")

    raw = mne.io.read_raw_gdf(train_file, preload=True)
    raw.filter(l_freq=8, h_freq=30)

    events, _ = mne.events_from_annotations(raw, chunk_duration=1.61)
    epochs = mne.Epochs(raw, events, event_id, tmin=-1, tmax=4, preload=True)
    epochs_train = epochs.copy().crop(tmin=0., tmax=4.)
    labels = epochs.events[:, -1]

    print("Training trials per class:", np.bincount(labels)[1:])

    one_class_models = {}
    for tgt_evt, tgt_label in event_id.items():
        print(f"\n=== Training One-Class Model for class {tgt_label} ===")

        y_all = epochs_train.events[:, -1]
        X_all = epochs_train.get_data()

        target_idx = np.where(y_all == tgt_label)[0]
        rest_idx = np.where(y_all != tgt_label)[0]

        rest_sample_size = max(1, int(0.2 * len(target_idx)))
        rest_sample_idx = np.random.choice(rest_idx, size=rest_sample_size, replace=False)

        selected_idx = np.concatenate([target_idx, rest_sample_idx])
        X_selected = X_all[selected_idx]
        y_selected = y_all[selected_idx]

        y_binary = np.zeros_like(y_selected)
        y_binary[y_selected == tgt_label] = 1

        csp = CSP(n_components=len(epochs_train.ch_names), reg=None, log=True, norm_trace=False)
        X_csp = csp.fit_transform(X_selected, y_binary)

        X_train, X_val, y_train, y_val = train_test_split(X_csp, y_binary, test_size=0.2, random_state=42, stratify=y_binary)

        selected_idx_rf = select_top_csp_features_with_rulefit(X_train, y_train, k=4, random_state=42)
        X_train_sel = X_train[:, selected_idx_rf]
        X_val_sel = X_val[:, selected_idx_rf]

        X_target_train = X_train_sel[y_train == 1]
        X_target_val = X_val_sel[y_val == 1]

        clf = make_pipeline(
            StandardScaler(),
            OneClassSVM(nu=0.1, kernel="rbf", gamma="auto")
        )
        clf.fit(X_target_train)

        preds = clf.predict(X_target_val)
        acc = np.mean(preds == 1)
        print(f"Class {tgt_label} One-Class RuleFit Accuracy: {acc:.3f}")

        one_class_models[tgt_label] = {"csp": csp, "clf": clf, "acc": acc, "sel": selected_idx_rf}

    return one_class_models


# ================== Test Models per Subject ==================
def test_subject(subject_id, one_class_models):
    test_file = f'A{subject_id:02d}E.gdf'
    print(f"\nLoading test data: {test_file}")

    raw_test = mne.io.read_raw_gdf(test_file, preload=True)
    raw_test.filter(l_freq=8, h_freq=30)

    events_test, _ = mne.events_from_annotations(raw_test, chunk_duration=1.61)
    epochs_test = mne.Epochs(raw_test, events_test, event_id, tmin=-1, tmax=4, preload=True)
    epochs_test = epochs_test.copy().crop(tmin=0., tmax=4.)
    labels_test = epochs_test.events[:, -1]
    X_test = epochs_test.get_data()

    print(f"Testing on {len(X_test)} trials")

    y_pred_all = []
    for trial in range(len(X_test)):
        X_trial = X_test[trial]
        class_level_votes = []
        for class_label, model in one_class_models.items():
            csp = model["csp"]
            clf = model["clf"]
            sel = model["sel"]

            X_csp = csp.transform(np.array([X_trial]))[:, sel]
            pred = clf.predict(X_csp)[0]
            score = clf.decision_function(X_csp)[0]
            if pred == 1:
                class_level_votes.append((class_label, score))

        final_pred = majorityVoting_secondLevel(class_level_votes)
        y_pred_all.append(final_pred)

    y_pred_all = np.array(y_pred_all)
    classified_idx = np.where(y_pred_all != 0)[0]

    if len(classified_idx) > 0:
        acc = np.mean(y_pred_all[classified_idx] == labels_test[classified_idx])
    else:
        acc = 0.0

    print(f"\nFinal One-Class Accuracy (on classified trials): {acc:.4f}")

    print_confusion_matrix(labels_test, y_pred_all, subject_id)
    print_class_distribution(labels_test, y_pred_all, subject_id)

    return acc, y_pred_all, labels_test


# ================== Main Loop ==================
all_accuracies = []
results_summary = []

for subject_id in range(1, 10):  # A01 to A09
    try:
        one_class_models = train_subject(subject_id)
        acc, y_pred, y_true = test_subject(subject_id, one_class_models)

        all_accuracies.append(acc)
        results_summary.append({
            'subject': f'A{subject_id:02d}',
            'accuracy': acc
        })

        print(f"\n{'=' * 70}")
        print(f"Subject A{subject_id:02d} Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print(f"{'=' * 70}")

    except Exception as e:
        print(f"\nError processing subject A{subject_id:02d}: {str(e)}")
        print("Skipping this subject...\n")


# ================== Final Summary ==================
print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)

for result in results_summary:
    print(f"{result['subject']}: {result['accuracy']:.4f} ({result['accuracy'] * 100:.2f}%)")

if all_accuracies:
    mean_acc = np.mean(all_accuracies)
    std_acc = np.std(all_accuracies)
    print("\n" + "=" * 70)
    print(f"Average Accuracy across all subjects: {mean_acc:.4f} ({mean_acc * 100:.2f}%)")
    print(f"Standard Deviation: {std_acc:.4f} ({std_acc * 100:.2f}%)")
    print(f"Min Accuracy: {np.min(all_accuracies):.4f} ({np.min(all_accuracies) * 100:.2f}%)")
    print(f"Max Accuracy: {np.max(all_accuracies):.4f} ({np.max(all_accuracies) * 100:.2f}%)")
    print("=" * 70)
else:
    print("\nNo subjects were successfully processed.")
