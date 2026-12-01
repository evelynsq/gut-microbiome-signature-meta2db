"""
Helper functions used in supervised denoising autoencoder classification workflow.
"""

from combatlearn import ComBat
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch import nn, optim
from autoencoder_model import SupervisedAutoencoder
import optuna

# Contaminant genus list detected in sequenced negative controls
# made for low-biomass samples like blood or airway swabs
# Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC4228153/table/Tab1/
# Excluded: Escherichia, Enterobacter, Streptococcus, Oxalobacter which have known roles in the gut
contaminants = {"Afipia", "Aquabacterium", "Asticcacaulis", "Aurantimonas", "Beijerinckia",
                "Bosea", "Bradyrhizobium", "Brevundimonas", "Caulobacter", "Craurococcus",
                "Devosia", "Hoeflea", "Mesorhizobium", "Methylobacterium", "Novosphingobium",
                "Ochrobactrum", "Paracoccus", "Pedomicrobium", "Phyllobacterium", "Rhizobium",
                "Roseomonas", "Sphingobium", "Sphingomonas", "Sphingopyxis",
                "Acidovorax", "Azoarcus", "Azospira", "Burkholderia", "Comamonas", "Cupriavidus",
                "Curvibacter", "Delftia", "Duganella", "Herbaspirillum", "Janthinobacterium",
                "Kingella", "Leptothrix", "Limnobacter", "Massilia", "Methylophilus",
                "Methyloversatilis", "Pelomonas", "Polaromonas", "Ralstonia",
                "Schlegelella", "Sulfuritalea", "Undibacterium", "Variovorax", "Acinetobacter", 
                "Enhydrobacter", "Nevskia", "Pseudoxanthomonas", "Psychrobacter", "Stenotrophomonas",
                "Xanthomonas", "Aeromicrobium", "Arthrobacter", "Beutenbergia", "Brevibacterium",
                "Corynebacterium", "Curtobacterium", "Dietzia", "Geodermatophilus", "Janibacter",
                "Kocuria", "Microbacterium", "Micrococcus", "Microlunatus", "Patulibacter", 
                "Propionibacterium", "Rhodococcus", "Tsukamurella", "Abiotrophia", "Bacillus", 
                "Brevibacillus", "Brochothrix", "Facklamia", "Paenibacillus", "Chryseobacterium", 
                "Dyadobacter", "Flavobacterium", "Hydrotalea", "Niastella", "Olivibacter", 
                "Pedobacter", "Wautersiella", "Deinococcus"}

def remove_contaminants(X: pd.DataFrame, contaminants: set = contaminants) -> pd.DataFrame:
    """Drop the genus feature columns found on the contaminant list."""
    lookup = {c.lower() for c in contaminants}
    to_drop = [col for col in X.columns if col.lower() in lookup]
    X_dropped = X.drop(columns=to_drop)
    print(f"Removing {len(to_drop)} contaminant features: {to_drop}")

    return X_dropped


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
    """
    Split data into its microbiome features and the disease status outcome.
    
    Parameters
    ----------
    disease_df
        Dataframe containing the filtered Meta2DB data for a certain disease category.

    Returns
    -------
    X
        The microbiome features abundance data of each subject
    y
        The encoded disease status of each subject
    """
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

    Parameters
    ----------
    train_data
        Training data we will filter the features presence by
    percentage
        Percentage of samples that the feature must have non-zero abundance of to be kept
    
    Returns
    -------
    The training data containing only features present in a certain percentage of samples.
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
        Feature training data
    XTest
        Feature testing data
    project_labels
        The project study labels for every sample in disease dataframe

    Returns
    -------
    The batch corrected training and testing data.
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

    Parameters
    ----------
    Xtrain_data
        Training data to be preprocessed
    Xother_data
        Validation or test data to be preprocessed

    Returns
    -------
    The training and validation/test data which has been batch corrected and standardized.
    """
    Xtrain_batch_corr, Xother_batch_corr = batch_correct_study(Xtrain_data, Xother_data, project_labels)

    # standardize data
    scaler = StandardScaler()
    XSTrain = scaler.fit_transform(Xtrain_batch_corr)
    XSOther = scaler.transform(Xother_batch_corr)

    return XSTrain, XSOther


def train_val(XSTrain: np.ndarray, ytrain: np.ndarray, XSVal: np.ndarray, 
              yval: np.ndarray | None =None, 
              # hyperparameters for model
              noise_std: float = 0.15, 
              ce_weight: float = 1, 
              recon_weight: float = 0.1,
              num_epochs: int = 35, 
              batch_size: int = 32,
              DArate: float = 0.7,
              lr: float = 1e-3, 
              weight_decay: float = 2e-2, 
              hidden_size: int = 64, 
              latent_size: int = 16, 
              seed: int = 0, 
              device: str = 'cpu') -> tuple[np.ndarray, list, list, list, nn.Module]:
    """
    Train a model per each fold and return the predicted probabilities for 
    validation data, along with total training loss, total validation loss, 
    and cross entropy validation losses.

    Returns
    -------
    Model's prediction probabilities, total training/validation losses,
    and cross-entropy specific validation losses.
    """
    torch.manual_seed(seed)

    # convert the data into tensors
    XTrain_ten = torch.tensor(XSTrain, dtype=torch.float32)
    ytrain_ten = torch.tensor(ytrain.to_numpy(), dtype=torch.long)
    XVal_ten = torch.tensor(XSVal, dtype=torch.float32).to(device)
    yval_ten = torch.tensor(yval.to_numpy(), dtype=torch.long).to(device) if yval is not None else None

    train_loader = DataLoader(TensorDataset(XTrain_ten, ytrain_ten), 
                              batch_size=batch_size, shuffle=True)

    # autoencoder model
    model = SupervisedAutoencoder(input_features=XTrain_ten.shape[1], 
                                  hidden_dim1=hidden_size, latent_dim=latent_size, 
                                  DArate = DArate).to(device)

    # optimizer and learning rate scheduler
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # loss
    mse_loss = nn.MSELoss()
    cross_entropy_loss = nn.CrossEntropyLoss() # this will apply softmax internally

    # train the model
    train_losses = []
    val_losses = []
    val_ce_losses = []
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
            ce_loss = cross_entropy_loss(logits, labels)                # cross entropy loss
            recon_loss = mse_loss(recon_features, features)             # reconstruction loss
            loss = (ce_loss * ce_weight) + (recon_loss * recon_weight)  # overall loss

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(features)

        scheduler.step()
        train_losses.append(train_loss / len(train_loader.dataset))

        # get validation loss
        if yval_ten is not None:
            model.eval()
            with torch.no_grad():
                # calculate reconstruction and cross entropy losses
                val_logits, val_recon = model(XVal_ten)
                val_ce = cross_entropy_loss(val_logits, yval_ten)
                val_rec = mse_loss(val_recon, XVal_ten)

                # get the combined loss
                val_loss = (val_ce * ce_weight) + (val_rec * recon_weight)
                val_losses.append(val_loss.item())
                val_ce_losses.append(val_ce.item())

    # final predictions on validation data and assess accuracy
    model.eval()
    with torch.no_grad():
        val_logits, _ = model(XVal_ten)

        # convert to probabilities
        probs = torch.softmax(val_logits, dim=1).cpu().numpy()

    return probs, train_losses, val_losses, val_ce_losses, model


def get_kfolds(XTrain, ytrain, disease_df, k=5, seed=0) -> list[list[np.ndarray]]:
    """
    Split data into stratified k folds.
    
    Parameters
    ----------
    XTrain
        Training feature data
    ytrain
        Training outcome data
    disease_df
        The project study labels for every sample in disease dataframe, to stratify data by
    k
        The number of folds
    seed
        Seed for reproducibility
    
    Returns
    -------
    Training and validation data splits per each fold
    """
    strat = disease_df.loc[XTrain.index, "project_name"] + "_" + ytrain.astype(str)
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)

    folds = [None]*k
    for i, (train_idx, val_idx) in enumerate(skf.split(XTrain, strat)):
        XSTrain, XSVal = preprocess_data(XTrain.iloc[train_idx, :], XTrain.iloc[val_idx, :], 
                                         disease_df['project_name'])
        
        folds[i] = [XSTrain, ytrain.iloc[train_idx], XSVal, ytrain.iloc[val_idx]]

    return folds


def objective(trial, kfolds, ce_weight, batch_size: int = 32, device: str = 'cpu', seed: int = 0):
    """
    Objective function for minimizing mean validation loss across k folds. Used by Optuna
    to determine optimal hyperparameters for model.

    Parameters
    ----------
    trial
        optuna.trial.Trial object created when we attempt to optimize for hyperparameters
    kfolds
        Precomputed k folds to be used in the objective function
    ce_weight
        Weight for cross entropy loss, which we will focus on minimizing in this objective function
    batch_size
        Mini batch size used during training/validation
    device
        Device which the tensors will live and be operated on
    seed
        Seed for reproducibility

    Returns
    -------
    The mean cross entropy loss across k folds, the objective to minimize
    """

    # all the hyperparams to test for optimization
    hidden_size = trial.suggest_int('hidden_dim1', 32, 128)
    latent_frac = trial.suggest_float('latent_frac', 0.1, 0.75) # latent needs to be a certain fraction of the hidden size
    latent_size = max(8, int(latent_frac * hidden_size))
    lr = trial.suggest_float('lr', 1e-4, 1e-3, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-2, 1e-1, log=True)
    noise_std = trial.suggest_float('noise_std', 0.1, 0.4)
    recon_weight = trial.suggest_float('recon_weight', 0.01, 1.0, log=True)
    DArate = trial.suggest_float('DArate', 0.1, 0.7)
    num_epochs = trial.suggest_int('num_epochs', 15, 45)

    # run a k-fold cross validation - optimize the mean validation loss across the folds
    fold_ce_losses = []
    for i, fold in enumerate(kfolds):
        _, _, _, val_ce_losses, _ = train_val(fold[0], fold[1], fold[2], fold[3],
                                           noise_std=noise_std, ce_weight=ce_weight, 
                                           recon_weight=recon_weight, num_epochs=num_epochs, 
                                           batch_size=batch_size, DArate=DArate,
                                           lr=lr, weight_decay=weight_decay, 
                                           hidden_size=hidden_size, latent_size=latent_size, 
                                           device=device, seed=seed + i)

        # add the validation loss of the last epoch for each fold
        fold_ce_losses.append(val_ce_losses[-1])

        # Prune across folds if early folds look bad
        trial.report(float(np.mean(fold_ce_losses)), i)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(fold_ce_losses))


def stratified_kfold_validation(kfolds,
                                seed: int = 0, device: str = 'cpu',
                                outfile: str | None = 'images/train-vs-val-loss.png',
                                # additional parameters required by train_val
                                noise_std: float = 0.15, 
                                ce_weight: float = 1, 
                                recon_weight: float = 0.1,
                                num_epochs: int = 35, 
                                batch_size: int = 32, 
                                DArate: float = 0.7,
                                lr: float = 1e-3,
                                weight_decay: float = 2e-2,
                                hidden_size: int = 64,
                                latent_size: int = 16) -> tuple[list[float], list[float]]:
    """
    Perform stratified k-fold cross validation with model, given a set of precomputed folds.
    """
    
    k = len(kfolds)
    validation_accur = [None]*k
    validation_aucs = [None]*k
    all_train_losses = [None]*k
    all_val_losses = [None]*k

    # use the folds we already computed, try out the model on this
    for i, (XSTrain, ytrain, XSVal, yval) in enumerate(kfolds):

        val_probs, train_losses, val_losses, _, _ = train_val(XSTrain, ytrain, XSVal, yval, 
                                                        lr = lr, weight_decay=weight_decay,
                                                        hidden_size=hidden_size, latent_size=latent_size,
                                                        noise_std=noise_std, ce_weight=ce_weight, 
                                                        DArate=DArate, recon_weight=recon_weight, 
                                                        num_epochs=num_epochs, batch_size=batch_size, 
                                                        device=device, seed=seed + i)

        # save the current new losses
        all_train_losses[i] = train_losses
        all_val_losses[i] = val_losses

        # get predictions from the probabilities returned - take the label with highest prob
        predY = np.argmax(val_probs, axis=1)
        prob_diseased = val_probs[:, 1]

        # get accuracy and AUC of current prediction
        accur = accuracy_score(yval, predY)
        auc = roc_auc_score(yval, prob_diseased)

        validation_accur[i] = accur
        validation_aucs[i] = auc

        print(f"Fold {i+1} - Final train loss: {train_losses[-1]:.5f}, Final validation loss: {val_losses[-1]:.5f}, Validation accuracy: {accur:.5f}, Validation AUC: {auc:.5f}")


    # save a plot of mean train vs. validation loss to file
    if outfile:
        xplot = range(1, num_epochs + 1)
        train_mean = np.mean(all_train_losses, axis=0)
        val_mean = np.mean(all_val_losses, axis=0)

        plt.plot(xplot, train_mean, label='Mean Train Loss')
        plt.plot(xplot, val_mean, label='Mean Validation Loss')
        plt.xlabel('Epoch')
        plt.xticks(xplot)
        plt.ylabel('Weighted Loss')
        plt.title(f"Average Training vs. Validation Loss Across {k}-Fold CV")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outfile, dpi=300)
        plt.close()

    return validation_accur, validation_aucs


def plot_confusion(ytest, predY, display_labels: list, outfile = None) -> None:
    """Plot and optionally save confusion matrix to file."""
    cm = confusion_matrix(ytest, predY)
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(cmap='Blues')
    plt.title("Confusion Matrix of Test Set Predictions")
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()


def plot_roc_curve(ytest, probs, outfile = None) -> None:
    """Plot and optionally save an ROC curve to file."""
    RocCurveDisplay.from_predictions(ytest, probs)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier", alpha=0.5, color='gray')
    plt.title("ROC AUC Curve of Test Set Predictions")
    plt.legend()
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()


def plot_precision_recall(ytest, probs, outfile = None) -> None:
    """Plot and optionally save a precision-recall curve to file."""
    PrecisionRecallDisplay.from_predictions(ytest, probs)
    plt.title("Precision-Recall Curve of Test Set Predictions")
    if outfile:
        plt.savefig(outfile, dpi=300)
    plt.close()

# Reference for making SHAP plots: 
# https://medium.com/@naveed88375/deep-learning-model-interpretability-with-shap-63598b7aeff8
def plot_shap_summary_bar(shap_values, XTrain, num_features, outfile=None) -> None:
    """Plot and optionally save SHAP summary bar plot."""
    shap.summary_plot(shap_values[:,:,1], feature_names = XTrain.columns,
                       max_display=num_features, plot_type='bar', show=False,
                       rng=np.random.default_rng(0))
    plt.title("Top Microbiome Genus-Level Features Driving Disease State Prediction")
    plt.xlabel("mean(|SHAP value|) for Diseased Class")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_summary_beeswarm(shap_values, XTrain, XSTest, num_features, outfile=None) -> None:
    """Plot and optionally save SHAP summary beeswarm plot."""
    shap.summary_plot(shap_values[:,:,1], XSTest, feature_names = XTrain.columns,
                       max_display=num_features, show=False,
                       rng=np.random.default_rng(0))
    plt.title("Top Microbiome Genus-Level Features Driving Disease State Prediction")
    plt.xlabel("SHAP Value (Impact on Diseased-Class Output)")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_waterfall(explainer, shap_values, XTrain, sample_idx, num_features, 
                        outfile = None) -> None:
    """Plot and optionally save SHAP waterfall plot for one sample showing 
    each feature's impact on its 'diseased' prediction decisions."""
    shap.plots._waterfall.waterfall_legacy(float(explainer.expected_value[1]), 
                                           shap_values[sample_idx,:,1], max_display=num_features,
                                           feature_names = XTrain.columns, show=False)
    plt.title(f"Top Microbiome Features' Impacts on Driving Disease Prediction\n(Test Sample {sample_idx})")
    if outfile:
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()


def plot_shap_force(explainer, shap_values, XTrain, XSTest, outfile) -> None:
    """Plot and save SHAP force plot as HTML file, 
    showing cumulative impact of all features on model predictions."""
    plot = shap.plots.force(float(explainer.expected_value[1]), shap_values[:,:,1], 
                            features = XSTest, feature_names = XTrain.columns)
    shap.save_html(outfile, plot)
    
