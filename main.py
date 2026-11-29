"""
Workflow for supervised denoising autoencoder classification of 
disease status for pulmonary disease studies.
"""

print("Importing libraries...")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.neural_network import MLPClassifier
from skbio.stats.composition import clr
from utils import *
import torch
print("Finished importing libraries")


# Parameters for autoencoder model
# set up device for use based on what is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 64
num_epochs = 100

# weights for classification and reconstruction loss
recon_weight = 0.1
ce_weight = 1

# level of noise to add on input features
noise_std = 0.15

seed = 0
np.random.seed(seed)
torch.manual_seed(seed)


# read in data
pulmonary_df = filter_disease_data('data/meta2db_combined_fecal_abundances.parquet', 'pulmonary')

# separate into training and outcome data
X, y = features_outcome_split(pulmonary_df)

# filter to keep only features present in at least a certain percentage of pulmonary samples
X = filter_feature_presence(X, 0.15)

# CLR transform microbiome abundance data first
pseudo_count = 0.5
clr_abundances = clr(X + pseudo_count)
clr_df = pd.DataFrame(clr_abundances, columns=X.columns, index=X.index)
print("CLR transformed data...")

# Train/test split data
strat_disease_study = pulmonary_df['project_name'] + "_" + y.astype(str)
XTrain, XTest, ytrain, ytest = train_test_split(clr_df, y, test_size=0.2,
                                                random_state=seed,
                                                stratify=strat_disease_study) # stratify by disease status + study
print("Data has been split into 80/20 train vs. test...")

# Batch correct with combatlearn + scale data with StandardScaler
XSTrain, XSTest = preprocess_data(XTrain, XTest, pulmonary_df['project_name'])
print("Batch correction has been applied and features have been standardized...\n")

# baseline MLP for comparison - will remove this later
baseline_mlp = """
print("Running a baseline MLP...")
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=0.1,
    max_iter=500,
    early_stopping=True,
    random_state=42)

mlp.fit(XSTrain, ytrain)
predY = mlp.predict(XSTest)
print(f"MLP Test Accuracy: {accuracy_score(ytest, predY)}")

predY_prob = mlp.predict_proba(XSTest)[:, 1]
auc = roc_auc_score(ytest, predY_prob)
print(f"MLP ROC AUC: {auc}\n")"""


# StratifiedKFold validation on the training/validation data
print("Performing stratified k-fold cross validation...")
k = 5
validation_accur, validation_aucs = stratified_kfold_validation(k, XTrain, ytrain, pulmonary_df)
print(f"\nFinal validation accuracies for each fold:\n {validation_accur}")
print(f"Final validation AUCs for each fold:\n {validation_aucs}\n")


# Evaluate on the test data now (was held out previously)
# preprocess the train and test data
XSTrain, XSTest = preprocess_data(XTrain, XTest, pulmonary_df['project_name'])

# get probabilities and final loss from training and test evaluation
probs, final_train_loss = train_val(XSTrain, ytrain, XSTest, 
                                    noise_std, ce_weight, recon_weight, 
                                    num_epochs, batch_size, device)
prob_diseased = probs[:, 1]
predY = np.argmax(probs, axis=1)

test_accur = accuracy_score(ytest, predY)
test_auc = roc_auc_score(ytest, prob_diseased)
print(f"Test accuracy: {test_accur}, Test AUC: {test_auc}")


## Plot results
# confusion matrix
display_labels = ['healthy', 'diseased']
cm_filename = 'images/confusion-matrix-test-set.png'
plot_confusion(ytest, predY, display_labels, outfile=cm_filename)

# ROC AUC curve
roc_filename = 'images/roc-curve-test-set.png'
plot_roc_curve(ytest, prob_diseased, outfile=roc_filename)

print("Test set metric plots have been saved to the 'images' subdirectory.")