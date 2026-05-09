

import training
import scoring
import deployment
import diagnostics
import reporting
import pandas as pd
import glob
import os
import json


# Load config.json and get environment variables
with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = config['input_folder_path']
prod_deployment_path = config['prod_deployment_path']
output_folder_path = config['output_folder_path']

##################Check and read new data
#first, read ingestedfiles.txt
ingested_files_log = os.path.join(prod_deployment_path, 'ingestedfiles.txt')
with open(ingested_files_log, 'r') as f:
    ingested_files = [line.strip() for line in f.readlines()]
#second, determine whether the source data folder has files that aren't listed in ingestedfiles.txt
source_files = glob.glob(os.path.join(input_folder_path, "*.csv"))
new_files = [f for f in source_files if os.path.basename(f) not in ingested_files]


##################Deciding whether to proceed, part 1
#if you found new data, you should proceed. otherwise, do end the process here
if not new_files:
    print("No new data found. Process ended.")
    exit()

print(f"New data found: {new_files}. Running ingestion...")
ingestion.merge_datasets() # Assuming this is your ingestion function

##################Checking for model drift
#check whether the score from the deployed model is different from the score from the model that uses the newest ingested data
with open(os.path.join(prod_deployment_path, 'latestscore.txt'), 'r') as f:
    deployed_score = float(f.read())
new_score = scoring.score_model()
##################Deciding whether to proceed, part 2
#if you found model drift, you should proceed. otherwise, do end the process here
new_score = scoring.score_model()
if new_score >= deployed_score:
    print(f"No model drift detected (New: {new_score}, Old: {deployed_score}). Process ended.")
    exit()

print(f"Model drift detected! (New: {new_score} < Old: {deployed_score}). Re-training...")

##################Re-deployment
#if you found evidence for model drift, re-run the deployment.py script
training.train_model()
deployment.store_model_into_pickle()

print(f"Model drift detected! (New: {new_score} < Old: {deployed_score}). Re-training...")
##################Diagnostics and reporting
#run diagnostics.py and reporting.py for the re-deployed model

################## Re-deployment
training.train_model()
deployment.store_model_into_pickle()

################## Diagnostics and reporting
# Update diagnostics and confusion matrix for the new production model
reporting.score_model()
# Note: Ensure app.py is running if diagnostics calls API endpoints
os.system("python apicalls.py")





