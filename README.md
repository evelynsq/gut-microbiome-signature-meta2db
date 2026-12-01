# Gut Microbiome Pulmonary Disease State Classification

Supervised denoising autoencoder workflow for disease state classification of subjects from pulmonary disease studies, originating from the [Meta2DB database](https://academic.oup.com/bioinformatics/article/42/7/btag422/8723243) curated by the Lawrence Livermore National Laboratory.


## Makefile Targets Information

- `environment`: Create conda environment. Activate this environment with `conda activate gut-microbiome-pulmonary`.

- `update`: Update existing conda environment if needed.

- `download`: Download Meta2DB files via Zenodo API. The downloaded data can be found in the `meta2db_data/` subfolder afterwards. If the Zenodo API is unavailable for whatever reason, you can also download the corresponding data on the [Zenodo](https://zenodo.org/records/17315984) or [Lawrence Livermore National Laboratory](https://gdo-meta2db.llnl.gov/downloads) database webpages.

- `extract`: Extract all the microbiome profile data from `meta2db_data/meta2db_microbiome profiles.zip`.

- `combine`: Combine all the Meta2DB studies' genus-level fecal microbiome data together, which will be saved into the file `data/meta2db_combined_fecal_abundances.parquet` unless otherwise specified.

- `run`: Perform disease state classification of Meta2DB pulmonary disease studies with the autoencoder model.

- `clean`: Remove `meta2db_data/` subdirectory from repository.


## Where to Start

1. Begin by creating your environment with `make environment`, and activate it with `conda activate gut-microbiome-pulmonary`.

2. Afterwards, you can optionally download the Meta2DB data with `make download`, then run `make combine` to create the `data/meta2db_combined_fecal_abundances.parquet` file if it does not already exist already in your `data/` subdirectory.

3. Otherwise, you can start with `make run` to perform the full denoising autoencoder classification workflow. Please note that tuning the hyperparameters across 50 trials will take a few minutes to run.

Output plots can be found in the `images/` subdirectory.


## Submodules

- `combine_meta2db_data.py`: Combines all the Meta2DB studies' genus-level data specific to the gut microbiome.
- `autoencoder_model.py`: Contains the implementation of the denoising autoencoder.
- `utils/preprocess_data.py`: Preprocesses the combined data (removing contaminants, filtering data to only pulmonary studies, batch correction, etc.)
- `utils/train_validate.py`: Train, validate, and evaluate autoencoder model.
- `utils/visualize_results.py`: Visualizing the results of the autoencoder classification workflow.

## Expected Example Output

`make run` should give you the following final output in your terminal with seed = 0:
```
Best Hyperparameters: {'hidden_dim1': 96, 'latent_frac': 0.4760955614536356, 'lr': 0.0006847398757900776, 'weight_decay': 0.011846931086917133, 'noise_std': 0.18099422691641434, 'recon_weight': 0.011262781878442794, 'DArate': 0.14110618769268365, 'num_epochs': 24}

Performing stratified k-fold cross validation with the final hyperparameters...

Fold 1 - Final train loss: 0.11570, Final validation loss: 0.31311, Validation accuracy: 0.87654, Validation AUC: 0.94065
Fold 2 - Final train loss: 0.12148, Final validation loss: 0.30789, Validation accuracy: 0.86420, Validation AUC: 0.94834
Fold 3 - Final train loss: 0.13517, Final validation loss: 0.31001, Validation accuracy: 0.87654, Validation AUC: 0.94005
Fold 4 - Final train loss: 0.15212, Final validation loss: 0.30521, Validation accuracy: 0.87500, Validation AUC: 0.94727
Fold 5 - Final train loss: 0.15723, Final validation loss: 0.33936, Validation accuracy: 0.85000, Validation AUC: 0.93034

Final validation accuracies for each fold:
 [0.8765432098765432, 0.8641975308641975, 0.8765432098765432, 0.875, 0.85]
Final validation AUCs for each fold:
 [0.9406451612903225, 0.9483418367346939, 0.9400510204081632, 0.947265625, 0.9303385416666666]

Test accuracy: 0.9405940594059405, Test AUC: 0.9795081967213114, Test F1 Score: 0.9508196721311475

              precision    recall  f1-score   support

     healthy       0.93      0.93      0.93        40
    diseased       0.95      0.95      0.95        61

    accuracy                           0.94       101
   macro avg       0.94      0.94      0.94       101
weighted avg       0.94      0.94      0.94       101

```

Recent Updates: 

- I added remove_contaminants() to remove some contaminants from the features

- Used SHAP to make some plots of the genus driving predictions. It's a little bit of a mixed picture biologically, we can just talk about this briefly but don't need to dive into interpreting all the top features I think.

- There was starting to be a lot of functions in utils.py, so I have separated them into different module files now based on their similar functions (preprocess_data.py, train_validate.py, visualize_results.py in `util/`)
