from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json
import shutil


##################Load config.json and correct path variable
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
prod_deployment_path = os.path.join(config['prod_deployment_path']) 


####################function for deployment
def store_model_into_pickle():
    """
    Copies the trained model, latest score, and record of ingested files 
    into the production deployment directory.
    """
    # 1. Define source paths (where the files currently live)
    model_source = os.path.join(config['output_model_path'], 'trainedmodel.pkl')
    score_source = os.path.join(config['output_model_path'], 'latestscore.txt')
    ingest_source = os.path.join(config['output_folder_path'], 'ingestedfiles.txt')
    
    # 2. Ensure the production deployment directory exists
    if not os.path.exists(prod_deployment_path):
        os.makedirs(prod_deployment_path)
    
    # 3. Copy the files into the deployment directory
    # shutil.copy() copies the file content and permissions
    shutil.copy(model_source, prod_deployment_path)
    shutil.copy(score_source, prod_deployment_path)
    shutil.copy(ingest_source, prod_deployment_path)
    
    print(f"Deployment complete. Files copied to: {prod_deployment_path}")

if __name__ == '__main__':
    store_model_into_pickle()