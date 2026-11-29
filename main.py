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
import optuna
print("Finished importing libraries")


# Parameters for autoencoder model
device = 'cuda' if torch.cuda.is_available() else 'cpu' # set up device for use based on what is available
batch_size = 32
num_epochs = 35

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


# tune hyperparameters with Optuna
k = 5
kfolds = get_kfolds(XTrain, ytrain, pulmonary_df, k=5, seed=seed)
print(f"Compute {k} folds to use during hyperparameter tuning...")

# fix the cross entropy loss weight + only vary recon_weight, because the ratio between them is what matters
ce_weight = 1
study = optuna.create_study(direction='minimize')
study.optimize(lambda trial: objective(trial, kfolds, ce_weight=ce_weight, 
                                       k=k, batch_size=batch_size, device=device), n_trials=50)
print(f"Best Hyperparameters: {study.best_params}")

# get the best hyperparameters found for final model
hidden_size = study.best_params['hidden_dim1']
latent_size = study.best_params['latent_dim']
lr = study.best_params['lr']
weight_decay = study.best_params['weight_decay']
noise_std = study.best_params['noise_std']
recon_weight = study.best_params['recon_weight']
num_epochs = study.best_params['num_epochs']

# final StratifiedKFold validation
print("Performing stratified k-fold cross validation with the final hyperparameters...")
k = 5
val_accur, val_aucs = stratified_kfold_validation(kfolds, seed, device, 
                                                  noise_std=noise_std, ce_weight=ce_weight,
                                                  recon_weight=recon_weight, num_epochs=num_epochs,
                                                  lr=lr, weight_decay=weight_decay, hidden_size=hidden_size,
                                                  latent_size=latent_size)

print(f"\nFinal validation accuracies for each fold:\n {val_accur}")
print(f"Final validation AUCs for each fold:\n {val_aucs}\n")


# Evaluate on the test data now (was held out previously)
# preprocess the train and test data
XSTrain, XSTest = preprocess_data(XTrain, XTest, pulmonary_df['project_name'])

# get final probabilities from training and test evaluation with new hyperparams
probs, _, _, _ = train_val(XSTrain, ytrain, XSTest, None,
                            noise_std=noise_std, 
                            ce_weight=ce_weight,
                            recon_weight=recon_weight,
                            num_epochs=num_epochs,
                            lr=lr, weight_decay=weight_decay, 
                            hidden_size=hidden_size,
                            latent_size=latent_size, device=device)
prob_diseased = probs[:,1]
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

print("Plots have been saved to the 'images' subdirectory.")


# Maybe later: compare to other models (logistic regression)


# Maybe later: see how we can get the microbiota features that are driving the predictions