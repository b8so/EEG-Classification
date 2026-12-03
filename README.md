# EEG Motor Imagery Classification

Graduation project at King Saud University (team project, supervised by Dr. Sofien Gannouni). Python scripts that classify four-class EEG motor imagery (left hand, right hand, foot, tongue) on the public BCI Competition IV Dataset 2a.

## Approach
- Load the GDF recordings with MNE and build epochs for the four motor imagery events.
- Extract CSP (Common Spatial Patterns) features.
- Select features with SFFS (sequential floating forward selection) or with RuleFit.
- Classify with LDA or One-Class SVM models, combined in an ensemble with multi-level majority voting.
- Evaluate per subject (A01-A09) with accuracy, confusion matrix and class distribution.

## Files
- `binary_classification_sffs.py`: pairwise binary classifiers (CSP + SFFS + LDA) combined by three-level majority voting.
- `one_class_rulefit.py`: one-class classifiers with RuleFit-based CSP feature selection.
- `one_class_sffs.py`: one-class classifiers with SFFS feature selection.

## Requirements
Python 3, `mne`, `numpy`, `scikit-learn`, `mlxtend`, and `imodels` (for RuleFit).

## Run
1. Download BCI Competition IV, Dataset 2a (GDF files, not included) from the official competition page.
2. Set the dataset folder in the `os.chdir(...)` line near the top of each script.
3. Run a script, for example `python binary_classification_sffs.py`.

## Notes
- This is an academic project and was evaluated offline on recorded data only.
- The robotic hand part of the project was demonstrated in simulation.
