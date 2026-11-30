"""
Workflow for supervised denoising autoencoder classification of 
disease status for pulmonary disease studies.
"""

print("Importing libraries...")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from skbio.stats.composition import clr
from utils import *
import torch
import optuna
print("Finished importing libraries")

# Parameters for autoencoder model
device = 'cuda' if torch.cuda.is_available() else 'cpu' # set up device for use based on what is available
batch_size = 32

seed = 0
np.random.seed(seed)
torch.manual_seed(seed)


###### Preprocessing data #####
# read in data
pulmonary_df = filter_disease_data('data/meta2db_combined_fecal_abundances.parquet', 'pulmonary')

# separate into training and outcome data
X, y = features_outcome_split(pulmonary_df)

# train/test split data
strat_disease_study = pulmonary_df['project_name'] + "_" + y.astype(str)
XTrain_all_feat, XTest_all_feat, ytrain, ytest = train_test_split(X, y, test_size=0.2,
                                                random_state=seed,
                                                stratify=strat_disease_study) # stratify by disease status + study
print("Data has been split into 80/20 train vs. test...")

# filter to keep only features present in at least a certain percentage of pulmonary training samples
XTrain_filt = filter_feature_presence(XTrain_all_feat, 0.15)
XTest_filt = XTest_all_feat[XTrain_filt.columns] # apply filter to testing data

# CLR transform microbiome abundance data first
pseudo_count = 0.5
XTrain = pd.DataFrame(clr(XTrain_filt + pseudo_count), columns=XTrain_filt.columns, index=XTrain_filt.index)
XTest = pd.DataFrame(clr(XTest_filt + pseudo_count), columns=XTest_filt.columns, index=XTest_filt.index)
print("CLR transformed data...")


##### Tune hyperparameters with Optuna #####
# precompute the k folds for cross validation, faster for hyperparam tuning
k = 5
kfolds = get_kfolds(XTrain, ytrain, pulmonary_df, k=5, seed=seed)
print(f"Compute {k} folds to use during hyperparameter tuning...")

# keep the cross entropy loss weight constant + only vary recon_weight, because the ratio between them is what matters
ce_weight = 1
study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
study.optimize(lambda trial: objective(trial, kfolds, ce_weight=ce_weight,
                                       batch_size=batch_size, device=device), n_trials=50)
print(f"Best Hyperparameters: {study.best_params}\n")

# get the best hyperparameters found for final model
hidden_size = study.best_params['hidden_dim1']
latent_frac = study.best_params['latent_frac']
latent_size = max(8, int(latent_frac * hidden_size))
lr = study.best_params['lr']
weight_decay = study.best_params['weight_decay']
noise_std = study.best_params['noise_std']
recon_weight = study.best_params['recon_weight']
num_epochs = study.best_params['num_epochs']


##### Final StratifiedKFold validation to see how the performance is doing now #####
print("Performing stratified k-fold cross validation with the final hyperparameters...\n")
k = 5
val_accur, val_aucs = stratified_kfold_validation(kfolds, seed, device, 
                                                  noise_std=noise_std, ce_weight=ce_weight,
                                                  recon_weight=recon_weight, num_epochs=num_epochs,
                                                  lr=lr, weight_decay=weight_decay, hidden_size=hidden_size,
                                                  latent_size=latent_size)

print(f"\nFinal validation accuracies for each fold:\n {val_accur}")
print(f"Final validation AUCs for each fold:\n {val_aucs}\n")


##### Evaluate on the test data now (was held out previously) #####
# preprocess the train and test data
XSTrain, XSTest = preprocess_data(XTrain, XTest, pulmonary_df['project_name'])

# get final probabilities from training and test evaluation with new hyperparams
probs, _, _, _ = train_val(XSTrain, ytrain, XSTest, None,
                           noise_std=noise_std, ce_weight=ce_weight, 
                           recon_weight=recon_weight, num_epochs=num_epochs, 
                           batch_size=batch_size, lr=lr, weight_decay=weight_decay, 
                           hidden_size=hidden_size, latent_size=latent_size, seed=seed, device=device)
prob_diseased = probs[:,1]
predY = np.argmax(probs, axis=1)

test_accur = accuracy_score(ytest, predY)
test_auc = roc_auc_score(ytest, prob_diseased)
test_f1_score = f1_score(ytest, predY)
print(f"Test accuracy: {test_accur}, Test AUC: {test_auc}, Test F1 Score: {test_f1_score}")


## Plot results
# confusion matrix
display_labels = ['healthy', 'diseased']
cm_filename = 'images/confusion-matrix-test-set.png'
plot_confusion(ytest, predY, display_labels, outfile=cm_filename)

# ROC AUC curve
roc_filename = 'images/roc-curve-test-set.png'
plot_roc_curve(ytest, prob_diseased, outfile=roc_filename)

# precision-recall curve
pr_filename = 'images/precision-recall-test-set.png'
plot_precision_recall(ytest, prob_diseased, outfile=pr_filename)

print("Plots have been saved to the 'images/' subdirectory.")


# Later: make any other helpful plots?


# Maybe later: compare to other models (logistic regression, MLP)


# Maybe later: see how we can get the microbiome features that are driving the predictions