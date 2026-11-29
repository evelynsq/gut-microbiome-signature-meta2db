environment:
	conda env create -f environment.yml

update:
	conda env update -n gut-microbiota-pulmonary -f environment.yml --prune

# download Meta2DB files via Zenodo API
download:
	zenodo_get 17315984 -o ./meta2db_data

# extract all the microbiome profile data from .zip
extract:
	unzip "./meta2db_data/meta2db_microbiome profiles.zip" -d ./meta2db_data

# combine all the Meta2DB studies' genus-level fecal microbiome data together
combine:
	python 1_combine-meta2db-data.py

clean:
	rm -rf ./meta2db_data

# to be continued once we have a more finalized implementation

