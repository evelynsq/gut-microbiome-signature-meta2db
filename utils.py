"""Helper functions"""

from combatlearn import ComBat
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch import nn, optim
from autoencoder_model import SupervisedAutoencoder

def filter_disease_data(filename: str = 'data/meta2db_combined_fecal_abundances.parquet',
                        disease_category: str = 'pulmonary') -> pd.DataFrame:
    """
    Read in combined data and filter it down to studies of a certain 
    disease category.
    """
    combined_df = pd.read_parquet(filename)
    print("Finished reading in abundance file...")
    print(f"Shape of dataframe: {combined_df.shape}")
    print(combined_df.head(), "\n")

    # get rid of any pre-diseased samples to simplify analysis
    combined_df = combined_df[combined_df['health_disease_stat'].isin(['control', 'diseased'])]

    # see how many samples per each disease category
    print(combined_df['disease_category'].value_counts(), "\n")

    # focus on only studies for a certain disease category
    disease_cat_focus = disease_category
    disease_rows = combined_df['disease_category'].isin([disease_cat_focus])
    disease_cat_df = combined_df.loc[disease_rows, :]

    # see how many diseased vs. healthy are in each study for this disease category
    print(disease_cat_df.groupby("project_name")["health_disease_stat"].value_counts(), "\n")

    return disease_cat_df

def features_outcome_split(disease_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split data into its microbiota features and the disease status outcome."""
    # take only numeric feature columns for X - drop other metadata
    X = disease_df.select_dtypes(include='number').copy()
    y = disease_df['health_disease_stat']
    print(f"{X.shape[1]} genus-level features")

    # encode disease status as 0: Control and 1: diseased
    y = y.map({'control': 0, 'diseased': 1}).astype(int)
    print(y.value_counts(), "\n")

    return X, y

def filter_feature_presence(train_data: pd.DataFrame, percentage: float = 0.15) -> pd.DataFrame:
    """
    Filter to only keep features present in at least a certain 
    percentage of samples of training data.
    """
    min_samples = int(percentage * train_data.shape[0])
    features_kept = (train_data > 0).sum() >= min_samples
    train_data = train_data.loc[:, features_kept].copy()
    print(f"Filter to keep only features present in at least {percentage} of samples")
    print(f"{train_data.shape[1]} features kept...")

    return train_data

def batch_correct_study(XTrain: pd.DataFrame, 
                        XTest: pd.DataFrame, 
                        project_labels: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform correction of cross-study batch effect with CombatLearn.
    
    Parameters
    ----------
    XTrain
        feature training data
    XTest
        feature testing data
    project_labels
        the corresponding project study labels for every sample in disease dataframe
    """
    # filter out non-zero variance features in the training data - might throw error with ComBat
    nonzero_var_cols = XTrain.columns[XTrain.var() > 1e-8]
    XTrain = XTrain[nonzero_var_cols]
    XTest = XTest[nonzero_var_cols]

    # correct for different study batch effect
    combat = ComBat(batch = project_labels, method='johnson')
    XTrain_combat = combat.fit_transform(XTrain)
    XTest_combat = combat.transform(XTest)

    return XTrain_combat, XTest_combat


def preprocess_data(Xtrain_data: np.ndarray, 
                    Xother_data: np.ndarray, 
                    project_labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit ComBat batch correction and scaling features with training data, then 
    apply transformations to a secondary dataset (i.e. validation or test set).
    """
    Xtrain_batch_corr, Xother_batch_corr = batch_correct_study(Xtrain_data, Xother_data, project_labels)

    # standardize data
    scaler = StandardScaler()
    XSTrain = scaler.fit_transform(Xtrain_batch_corr)
    XSOther = scaler.transform(Xother_batch_corr)

    return XSTrain, XSOther


def train_val(XSTrain, ytrain, XSVal, noise_std: float = 0.15,
              ce_weight: float = 1, recon_weight: float = 0.1,
              num_epochs: int = 100, batch_size: int = 64, 
              device: str = 'cpu'):
    """
    Train a model per each fold and return the predicted probabilities for 
    validation data.
    """
    # convert the data into tensors
    XTrain_ten = torch.tensor(XSTrain, dtype=torch.float32)
    ytrain_ten = torch.tensor(ytrain.to_numpy(), dtype=torch.long)
    XVal_ten = torch.tensor(XSVal, dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(XTrain_ten, ytrain_ten), 
                              batch_size=batch_size, shuffle=True)

    # autoencoder model
    model = SupervisedAutoencoder(input_features=XTrain_ten.shape[1], 
                                  hidden_dim1=128, latent_dim=48).to(device)

    # optimizer and learning rate scheduler
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # loss
    mse_loss = nn.MSELoss()
    cross_entropy_loss = nn.CrossEntropyLoss()

    final_train_loss = 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            # clear out old gradients for each training step
            optimizer.zero_grad()

            # add Gaussian noise to the training data features
            noisy_features = features + noise_std * torch.randn_like(features)

            # forward pass of noisy data
            logits, recon_features = model(noisy_features)

            # check loss
            ce_loss = cross_entropy_loss(logits, labels) # logits
            recon_loss = mse_loss(recon_features, features) # reconstruction loss
            loss = (ce_loss * ce_weight) + (recon_loss * recon_weight) # overall loss

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(features)

        scheduler.step()
        final_train_loss = train_loss / len(train_loader.dataset)

    model.eval()
    # make predictions on test data and assess accuracy
    with torch.no_grad():
        val_logits, _ = model(XVal_ten)

        # convert to probabilities
        probs = torch.softmax(val_logits, dim=1).cpu().numpy()

    return probs, final_train_loss


def stratified_kfold_validation(k: int, 
                                XTrain: np.ndarray, 
                                ytrain: np.ndarray, 
                                disease_df: pd.DataFrame,
                                seed: int = 0,
                                # additional parameters required by train_val
                                noise_std: float = 0.15, 
                                ce_weight: float = 1, 
                                recon_weight: float = 0.1,
                                num_epochs: int = 100, 
                                batch_size: int = 64, 
                                device: str = 'cpu') -> tuple[list[float], list[float]]:
    
    """Perform stratified k-fold cross validation."""
    # make sure we keep the same proportion of diseased patients per project in each fold
    strat_disease_study = disease_df.loc[XTrain.index, "project_name"] + "_" + ytrain.astype(str)
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)

    validation_accur = [None]*k
    validation_aucs = [None]*k

    # be sure to also stratify while keeping same disease + study proportions
    for i, (train_index, val_index) in enumerate(skf.split(XTrain, strat_disease_study)):

        # get the train and validation data of the current fold
        ytrain_split = ytrain.iloc[train_index]
        yval_split = ytrain.iloc[val_index]

        # preprocess + split the current fold data, then train on the processed data
        XSTrain_split, XSVal_split = preprocess_data(XTrain.iloc[train_index,:], 
                                                    XTrain.iloc[val_index,:], disease_df['project_name'])
        val_probs, train_loss = train_val(XSTrain_split, ytrain_split, XSVal_split,
                                          noise_std=noise_std, ce_weight=ce_weight, recon_weight=recon_weight,
                                          num_epochs=num_epochs, batch_size=batch_size, device=device)

        # get predictions from the probabilities returned - take the label with highest prob
        predY = np.argmax(val_probs, axis=1)
        prob_diseased = val_probs[:, 1]

        # get accuracy and AUC of current prediction
        accur = accuracy_score(yval_split, predY)
        auc = roc_auc_score(yval_split, prob_diseased)

        validation_accur[i] = accur
        validation_aucs[i] = auc

        print(f"Fold {i+1} - Final train loss: {train_loss:.5f}, Validation accuracy: {accur:.5f}, Validation AUC: {auc:.5f}")

    return validation_accur, validation_aucs


def plot_confusion(ytest, predY, display_labels: list, 
                   outfile = None):
    """Plot and optionally save confusion matrix to file."""
    cm = confusion_matrix(ytest, predY)
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(cmap='Blues')
    plt.title("Confusion Matrix of Test Set Predictions")
    if outfile:
        plt.savefig(outfile, dpi=300)


def plot_roc_curve(ytest, probs, outfile = None):
    """Plot and optionally save an ROC curve."""
    RocCurveDisplay.from_predictions(ytest, probs)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier", alpha=0.5, color='gray')
    plt.title("ROC AUC Curve of Test Set Predictions")
    plt.legend()
    if outfile:
        plt.savefig(outfile, dpi=300)
