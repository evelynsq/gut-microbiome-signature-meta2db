environment:
	conda env create -f environment.yml

update:
	conda env update -n gut-microbiome-pulmonary -f environment.yml --prune

# download Meta2DB files via Zenodo API
download:
	zenodo_get 17315984 -o ./data/meta2db_data

# extract all the microbiome profile data from .zip
extract: data/meta2db_data/meta2db_microbiome profiles.zip
	unzip "./meta2db_data/meta2db_microbiome profiles.zip" -d ./meta2db_data

# combine all the Meta2DB studies' genus-level fecal microbiome data together
combine: combine_meta2db_data.py
	python combine_meta2db_data.py

# perform disease state classification of Meta2DB pulmonary disease studies with model
run: main.py autoencoder_model.py utils/preprocess_data.py utils/train_validate.py utils/visualize_results.py
	python main.py

clean:
	rm -rf ./data/meta2db_data

