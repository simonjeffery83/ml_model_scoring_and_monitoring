from flask import Flask, session, jsonify, request
import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json

###################Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
model_path = os.path.join(config['output_model_path']) 


#################Function for training the model
def train_model():
    # Read in finaldata.csv
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    
    # Prepare features (X) and target (y)
    # drop 'corporation' as per instructions; 'exited' is our target
    X = df[['lastmonth_activity', 'lastyear_activity', 'number_of_employees']]
    y = df['exited']
    #use this logistic regression for training
    model = LogisticRegression(C=1.0, class_weight=None, dual=False, fit_intercept=True,
                                intercept_scaling=1, max_iter=100,
                                n_jobs=None,
                                random_state=0, solver='liblinear', tol=0.0001, verbose=0,
                                warm_start=False)
    
    #fit the logistic regression to your data
    model.fit(X, y)
    
    # Create directory if it doesn't exist
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    full_model_path = os.path.join(model_path, 'trainedmodel.pkl')
    with open(full_model_path, 'wb') as file:
        pickle.dump(model, file)
        
    print(f"Model trained and saved to {full_model_path}")

if __name__ == '__main__':
    train_model()