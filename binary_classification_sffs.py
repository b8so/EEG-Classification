import os
import numpy as np
import mne
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from collections import Counter
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

# ================== Change directory ==================
os.chdir(r"path/to/BCICIV_2a_gdf")  # set this to your local dataset folder

# ================== Event IDs (4 classes) ==================
event_id = {
    '769': 1,  # Left hand
    '770': 2,  # Right hand
    '771': 3,  # Foot
    '772': 4  # Tongue
}

class_names = {1: 'Left Hand', 2: 'Right Hand', 3: 'Foot', 4: 'Tongue'}


def majorityVoting_secondLevel(votes, tgt_label, tgt_conf_sum, outlier_support):
    """
    votes: list of ints, each either +tgt_label (target wins) or -tgt_label (outlier wins)
    tgt_label: int in {1..4}
    tgt_conf_sum: float, sum of P(target) across pairwise experts that voted for target
    outlier_support: dict {out_id: {"count": k, "conf": sum_of_P(out_id)}}

    Returns: (chosen_label, chosen_confidence)
             chosen_label is in {1,2,3,4}, NOT signed.
    """
    positives = sum(1 for v in votes if v > 0)
    negatives = len(votes) - positives

    # Clear win by count
    if positives > negatives:
        return tgt_label, float(tgt_conf_sum)

    if negatives > positives:
        # choose the outlier with max count; tie-break by highest confidence
        max_count = max(v["count"] for v in outlier_support.values())
        candidates = [lab for lab, v in outlier_support.items() if v["count"] == max_count]
        if len(candidates) == 1:
            out = candidates[0]
        else:
            out = max(candidates, key=lambda c: outlier_support[c]["conf"])
        return out, float(outlier_support[out]["conf"])

    # Tie by count → compare target confidence vs best outlier confidence
    neg_conf_best = 0.0
    picked_out = None
    if outlier_support:
        max_count = max(v["count"] for v in outlier_support.values())
        candidates = [lab for lab, v in outlier_support.items() if v["count"] == max_count]
        picked_out = max(candidates, key=lambda c: outlier_support[c]["conf"])
        neg_conf_best = outlier_support[picked_out]["conf"]

    if tgt_conf_sum >= neg_conf_best:
        return tgt_label, float(tgt_conf_sum)
    else:
        return picked_out, float(neg_conf_best)


def majorityVoting_thirdLevel(class_level_votes):
    """
    class_level_votes: list of (label, conf_sum) from the 4 class ensembles
                       label ∈ {1,2,3,4}; conf_sum is the accumulated confidence
    Returns: final label in {1,2,3,4}
    """
    labels_only = [lab for lab, _ in class_level_votes]
    counts = Counter(labels_only)
    top = max(counts.values())
    finalists = [lab for lab, c in counts.items() if c == top]

    if len(finalists) == 1:
        return finalists[0]

    # tie → pick the label with the largest total confidence
    conf_totals = {lab: 0.0 for lab in finalists}
    for lab, conf in class_level_votes:
        if lab in conf_totals:
            conf_totals[lab] += conf
    return max(finalists, key=lambda lab: conf_totals[lab])


def print_confusion_matrix(y_true, y_pred, subject_id):
    """Print a nicely formatted confusion matrix"""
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

    # Print column totals
    print("Predicted: ", end="")
    col_sums = cm.sum(axis=0)
    for val in col_sums:
        print(f"{val:>12}", end="")
    print()


def print_class_distribution(y_true, y_pred, subject_id):
    """Print class distribution comparison"""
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


# ================== Function to train binary classifiers with SFFS ==================
def train_binary_classifier(class_a, class_b, raw, events, verbose=False):
    """Train CSP+SFFS+LDA for two classes"""

    event_id_binary = {class_a["event_id"]: class_a["target"], class_b["event_id"]: class_b["outlier"]}
    epochs = mne.Epochs(raw, events, event_id_binary, tmin=-1, tmax=4, preload=True, verbose=False)
    epochs_train = epochs.copy().crop(tmin=0., tmax=4.)
    labels = epochs.events[:, -1]

    # Get number of channels
    n_channels = epochs_train.get_data().shape[1]

    # Apply CSP with n_components = number of channels
    csp = CSP(n_components=n_channels, reg=None, log=True, norm_trace=False)
    X = csp.fit_transform(epochs_train.get_data(), labels)

    if verbose:
        print(f"  Training {class_names[class_a['target']]} vs {class_names[class_b['outlier']]}")

    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42)

    # Base classifier for SFFS
    base_clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))

    # Apply SFFS feature selection
    sffs = SFS(base_clf,
               k_features='best',  # Select best number of features
               forward=True,
               floating=True,
               scoring='accuracy',
               cv=3,  # 3-fold cross-validation
               n_jobs=-1,
               verbose=0)

    sffs.fit(X_train, y_train)

    # Get selected features
    selected_features = list(sffs.k_feature_idx_)

    if verbose:
        print(f"    Selected {len(selected_features)} features: {selected_features}")

    # Train final classifier on selected features only
    X_train_selected = X_train[:, selected_features]
    X_test_selected = X_test[:, selected_features]

    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))
    clf.fit(X_train_selected, y_train)

    # Evaluation of the built Model
    score = clf.score(X_test_selected, y_test)

    if verbose:
        print(f"    Accuracy: {score:.4f}")

    return clf, csp, selected_features, score


def _proba_for_label(clf, X_csp, label):
    """Get probability for a specific class label using the LDA step"""
    proba_vec = clf.predict_proba(X_csp)[0]
    lda = clf.named_steps['lineardiscriminantanalysis']
    idx = int(np.where(lda.classes_ == label)[0][0])
    return float(proba_vec[idx])


def train_subject(subject_id, verbose=True):
    """Train classifiers for a single subject"""
    print(f"\n{'=' * 70}")
    print(f"Processing Subject {subject_id}")
    print(f"{'=' * 70}")

    # ================== Load Training Data ==================
    train_file = f'A{subject_id:02d}T.gdf'
    print(f"Loading training data: {train_file}")

    raw = mne.io.read_raw_gdf(train_file, preload=True, verbose=False)
    raw.filter(l_freq=8, h_freq=30, verbose=False)

    # ================== Extract Events ==================
    events, _ = mne.events_from_annotations(raw, chunk_duration=1.61, verbose=False)

    # ================== Epochs ==================
    epochs = mne.Epochs(raw, events, event_id, tmin=-1, tmax=4, preload=True, verbose=False)
    epochs_train = epochs.copy().crop(tmin=0., tmax=4.)
    labels = epochs.events[:, -1]

    print(f"Training trials per class: {np.bincount(labels)[1:]}")

    if verbose:
        print("\nTraining binary classifiers with SFFS feature selection:")

    # ================== Train all pairwise classifiers ==================
    ensembles = []
    feature_summary = []  # Track feature selection across classifiers

    for k1, v1 in event_id.items():
        binary_classifiers = []
        for k2, v2 in event_id.items():
            if k1 != k2:
                clf, csp, selected_features, score = train_binary_classifier(
                    {"event_id": k1, "target": v1},
                    {"event_id": k2, "outlier": v2},
                    raw, events, verbose=verbose)

                binary_clf = {
                    "outlier": v2,
                    "outlier_event_id": k2,
                    "clf": clf,
                    "csp": csp,
                    "selected_features": selected_features,
                    "score": score
                }
                binary_classifiers.append(binary_clf)

                # Track feature selection
                feature_summary.append({
                    'pair': f"{class_names[v1]} vs {class_names[v2]}",
                    'n_features': len(selected_features),
                    'accuracy': score
                })

        ensemble = {"target": v1, "target_event_id": k1, "binary_classifiers": binary_classifiers}
        ensembles.append(ensemble)

    # Print feature selection summary
    if verbose:
        print("\n--- Feature Selection Summary ---")
        avg_features = np.mean([f['n_features'] for f in feature_summary])
        print(f"Average features selected: {avg_features:.1f} out of {epochs_train.get_data().shape[1]}")
        print(
            f"Range: {min(f['n_features'] for f in feature_summary)} - {max(f['n_features'] for f in feature_summary)}")

    return ensembles


def test_subject(subject_id, ensembles, verbose=True):
    """Test classifiers on evaluation data for a single subject"""
    # ================== Test on Evaluation Data ==================
    test_file = f'A{subject_id:02d}E.gdf'
    print(f"\nLoading test data: {test_file}")

    raw_test = mne.io.read_raw_gdf(test_file, preload=True, verbose=False)
    raw_test.filter(l_freq=8, h_freq=30, verbose=False)

    events_test, _ = mne.events_from_annotations(raw_test, chunk_duration=1.61, verbose=False)
    epochs_test = mne.Epochs(raw_test, events_test, event_id, tmin=-1, tmax=4, preload=True, verbose=False)
    epochs_test = epochs_test.copy().crop(tmin=0., tmax=4.)
    labels_test = epochs_test.events[:, -1]

    X_test = epochs_test.get_data()

    print(f"Testing on {len(X_test)} trials")

    # ================== Multi-layered Majority Voting ==================
    y_pred_all = []
    for trial in range(len(X_test)):
        X_trial = X_test[trial]

        # -------- Layer 2: each class produces one vote
        class_level_votes = []
        for ensemble in ensembles:
            tgt = ensemble["target"]

            # Layer 1: gather pairwise votes + confidences
            tgt_wins = 0
            tgt_conf_sum = 0.0
            outlier_support = {}
            firstLevelDecisions = []

            for m in ensemble["binary_classifiers"]:
                csp = m["csp"]
                clf = m["clf"]
                selected_features = m["selected_features"]

                # Apply CSP transformation
                X_csp = csp.transform(np.array([X_trial]))

                # Use only selected features for prediction
                X_csp_selected = X_csp[:, selected_features]

                pred = clf.predict(X_csp_selected)[0]

                if pred == tgt:
                    firstLevelDecisions.append(pred)
                    tgt_wins += 1
                    tgt_conf_sum += _proba_for_label(clf, X_csp_selected, tgt)
                else:
                    firstLevelDecisions.append(-1 * tgt)
                    out = m["outlier"]
                    outlier_support.setdefault(out, {"count": 0, "conf": 0.0})
                    outlier_support[out]["count"] += 1
                    outlier_support[out]["conf"] += _proba_for_label(clf, X_csp_selected, out)

            # Layer 2 decision for this class
            if tgt_wins >= 2:
                class_level_votes.append((tgt, tgt_conf_sum))
            else:
                if outlier_support:
                    max_count = max(v["count"] for v in outlier_support.values())
                    candidates = [c for c, v in outlier_support.items() if v["count"] == max_count]
                    if len(candidates) == 1:
                        picked = candidates[0]
                    else:
                        picked = max(candidates, key=lambda c: outlier_support[c]["conf"])
                    class_level_votes.append((picked, outlier_support[picked]["conf"]))
                else:
                    class_level_votes.append((tgt, 0.0))

        # -------- Layer 3: global majority across the 4 class-level votes
        final_pred = majorityVoting_thirdLevel(class_level_votes)
        y_pred_all.append(final_pred)

    # ================== Calculate Accuracy ==================
    acc = np.mean(np.array(y_pred_all) == labels_test)

    return acc, y_pred_all, labels_test


# ================== Main Loop: Process All Subjects ==================
all_accuracies = []
results_summary = []

for subject_id in range(1, 10):  # Subjects A01 to A09
    try:
        # Train on subject's training data
        ensembles = train_subject(subject_id, verbose=True)

        # Test on subject's evaluation data
        acc, y_pred, y_true = test_subject(subject_id, ensembles, verbose=True)

        all_accuracies.append(acc)
        results_summary.append({
            'subject': f'A{subject_id:02d}',
            'accuracy': acc
        })

        print(f"\n{'=' * 70}")
        print(f"Subject A{subject_id:02d} Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print(f"{'=' * 70}")

        # Print confusion matrix
        print_confusion_matrix(y_true, y_pred, subject_id)

        # Print class distribution comparison
        print_class_distribution(y_true, y_pred, subject_id)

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
