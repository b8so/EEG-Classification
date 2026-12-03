# EEG Motor Imagery Classification

Graduation project at King Saud University (team project, supervised by Dr. Sofien Gannouni). Python scripts that classify four-class EEG motor imagery (left hand, right hand, foot, tongue) on the public BCI Competition IV Dataset 2a.

## Approach
- Load the GDF recordings with MNE and build epochs for the four motor imagery events.
- Extract CSP (Common Spatial Patterns) features.
- Select features with SFFS (sequential floating forward selection) or with RuleFit.
- Classify with LDA or One-Class SVM models, combined in an ensemble with multi-level majority voting.
- Evaluate per subject (A01-A09) with accuracy, confusion matrix and class distribution.

## Files
- `Binary Classification SFFS.txt`: pairwise binary classifiers (CSP + SFFS + LDA) combined by three-level majority voting.
- `One-Class Classifier -Rulefit.txt`: one-class classifiers with RuleFit-based CSP feature selection.
- `One-Class Classifier-SFSS.txt`: one-class classifiers with SFFS feature selection.

## Requirements
Python 3, `mne`, `numpy`, `scikit-learn`, `mlxtend`, and `imodels` (for RuleFit).

## Dataset
BCI Competition IV, Dataset 2a (not included). Download it from the official competition page and set the dataset folder path at the top of each script (`os.chdir(...)`).

## Notes
- This is an academic project and was evaluated offline on recorded data only.
- The robotic hand part of the project was demonstrated in simulation.
