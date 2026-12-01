"""
Helper functions for preprocessing Meta2DB combined data 
(removing contaminants, filtering data to only pulmonary studies, batch correction, 
filtering features by sample presence, and splitting data to features and outcome).
"""

from combatlearn import ComBat
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Contaminant genus list detected in negative controls, 
# originally made for low-biomass samples like blood or airway swabs.
# Source: https://pmc.ncbi.nlm.nih.gov/articles/PMC4228153/table/Tab1/
# Excluded: Escherichia, Enterobacter, Streptococcus, Oxalobacter which have known roles in the gut
contaminants = {"Afipia", "Aquabacterium", "Asticcacaulis", "Aurantimonas", "Beijerinckia",
                "Bosea", "Bradyrhizobium", "Brevundimonas", "Caulobacter", "Craurococcus",
                "Devosia", "Hoeflea", "Mesorhizobium", "Methylobacterium", "Novosphingobium",
                "Ochrobactrum", "Paracoccus", "Pedomicrobium", "Phyllobacterium", "Rhizobium",
                "Roseomonas", "Sphingobium", "Sphingomonas", "Sphingopyxis", "Acidovorax", 
                "Azoarcus", "Azospira", "Burkholderia", "Comamonas", "Cupriavidus",
                "Curvibacter", "Delftia", "Duganella", "Herbaspirillum", "Janthinobacterium",
                "Kingella", "Leptothrix", "Limnobacter", "Massilia", "Methylophilus",
                "Methyloversatilis", "Pelomonas", "Polaromonas", "Ralstonia", "Schlegelella", 
                "Sulfuritalea", "Undibacterium", "Variovorax", "Acinetobacter", "Enhydrobacter", 
                "Nevskia", "Pseudoxanthomonas", "Psychrobacter", "Stenotrophomonas",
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


def batch_correct_scaling(Xtrain_data: np.ndarray, Xother_data: np.ndarray, 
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