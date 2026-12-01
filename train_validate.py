"""
Helper functions for training, validation, and evaluation in supervised denoising autoencoder 
classification workflow.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch import nn, optim
from autoencoder_model import SupervisedAutoencoder
import optuna
from preprocess_data import batch_correct_scaling, batch_correct_study


def train_val(XSTrain: np.ndarray, ytrain: np.ndarray, 
              XSOther: np.ndarray, yval: np.ndarray | None =None, 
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
    XVal_ten = torch.tensor(XSOther, dtype=torch.float32).to(device)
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
        XSTrain, XSVal = batch_correct_scaling(XTrain.iloc[train_idx, :], XTrain.iloc[val_idx, :], 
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