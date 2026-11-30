# Gut Microbiome Pulmonary Disease State Classification

Supervised denoising autoencoder workflow for disease state classification of subjects from pulmonary disease studies, originating from the [Meta2DB database](https://academic.oup.com/bioinformatics/article/42/7/btag422/8723243).


## Makefile Targets Information

- `environment`: Create conda environment. Activate this environment with `conda activate gut-microbiome-pulmonary`.

- `update`: Update existing conda environment if needed.

- `download`: Download Meta2DB files via Zenodo API. Downloaded data can be found in `meta2db_data/` subfolder afterwards. If the Zenodo API is unavailable for whatever reason, you can also download the corresponding data on the [Zenodo](https://zenodo.org/records/17315984) or the [Lawrence Livermore National Laboratory](https://gdo-meta2db.llnl.gov/downloads) websites.

- `extract`: Extract all the microbiome profile data from `meta2db_data/meta2db_microbiome profiles.zip`.

- `combine`: Combine all the Meta2DB studies' genus-level fecal microbiome data together, which will be saved into the file `data/meta2db_combined_fecal_abundances.parquet` unless otherwise specified.

- `run`: Perform disease state classification of Meta2DB pulmonary disease studies with the autoencoder model.

- `clean`: Remove `meta2db_data/` subdirectory from repository.


## Where to Start

Begin by creating your environment with `make environment`, and activate it with `conda activate gut-microbiome-pulmonary`.

Afterwards, you can optionally download the Meta2DB data with `make download`, then run `make combine` to create the `data/meta2db_combined_fecal_abundances.parquet` file if it does not already exist already in your `data/` subdirectory.

Otherwise, you can start with `make run` to perform the full denoising autoencoder classification workflow. Please note that tuning the hyperparameters across 50 trials will take a few minutes to run.

Output plots can be found in the `images/` subdirectory.


## Some Noteworthy Files

- `utils.py`: Helper functions that are used in the `main.py` workflow.

- `autoencoder_model.py`: Contains the implementation of the denoising autoencoder.

<br>

`make run` should give you the following final output in your terminal (seed 0):
```
Best Hyperparameters: {'hidden_dim1': 126, 'latent_frac': 0.4931495878342799, 'lr': 0.0005486098228809554, 'weight_decay': 0.010944295036553198, 'noise_std': 0.18484208877292288, 'recon_weight': 0.017393745944806985, 'DArate': 0.27768411851328695, 'num_epochs': 18}

Performing stratified k-fold cross validation with the final hyperparameters...

Fold 1 - Final train loss: 0.16585, Final validation loss: 0.35063, Validation accuracy: 0.87654, Validation AUC: 0.92903
Fold 2 - Final train loss: 0.19915, Final validation loss: 0.32964, Validation accuracy: 0.87654, Validation AUC: 0.94962
Fold 3 - Final train loss: 0.16144, Final validation loss: 0.34817, Validation accuracy: 0.85185, Validation AUC: 0.93304
Fold 4 - Final train loss: 0.18814, Final validation loss: 0.31626, Validation accuracy: 0.86250, Validation AUC: 0.94531
Fold 5 - Final train loss: 0.16183, Final validation loss: 0.36692, Validation accuracy: 0.82500, Validation AUC: 0.91862

Final validation accuracies for each fold:
 [0.8765432098765432, 0.8765432098765432, 0.8518518518518519, 0.8625, 0.825]
Final validation AUCs for each fold:
 [0.9290322580645161, 0.9496173469387755, 0.9330357142857143, 0.9453125, 0.9186197916666666]

Test accuracy: 0.9306930693069307, Test AUC: 0.9766393442622952
```

Please read through the code so we can all have a good baseline understanding before the presentation!! And let me know if anything is unclear :)