from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json
from sklearn.metrics import f1_score


#################Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
test_data_path = os.path.join(config['test_data_path']) 

model_path = os.path.join(config['output_model_path']) 
#################Function for model scoring
def score_model():
    # Load the trained model
    with open(os.path.join(model_path, 'trainedmodel.pkl'), 'rb') as model_file:
        model = pickle.load(model_file) #
    
    # Load test data
    test_df = pd.read_csv(os.path.join(test_data_path, 'testdata.csv')) #
    
    # Prepare test features (X) and target (y)
    # Ensure features match exactly what was used in training
    X_test = test_df[['lastmonth_activity', 'lastyear_activity', 'number_of_employees']]
    y_test = test_df['exited']
    
    # Calculate predictions and F1 score
    predictions = model.predict(X_test) #
    # For binary classification, use average='binary' (default)
    f1 = f1_score(y_test, predictions) #
    
    # Write the result to latestscore.txt
    score_file_path = os.path.join(model_path, 'latestscore.txt')
    with open(score_file_path, 'w') as score_file:
        score_file.write(str(f1))
    
    print(f"Model scored successfully. F1 Score: {f1}")
    return f1

if __name__ == '__main__':
    score_model()