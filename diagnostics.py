
import pandas as pd
import numpy as np
import timeit
import os
import json
import timeit
import os
import json
import pickle
import subprocess

##################Load config.json and get environment variables
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
test_data_path = os.path.join(config['test_data_path']) 
prod_deployment_path = os.path.join(config['prod_deployment_path'])
##################Function to get model predictions
def model_predictions(dataset=None):
    """
    Loads the deployed model and returns predictions for the provided dataset.
    """
    # Load test data if no dataset is provided
    if dataset is None:
        dataset = pd.read_csv(os.path.join(test_data_path, 'testdata.csv'))
    
    # Load the deployed model
    model_file = os.path.join(prod_deployment_path, 'trainedmodel.pkl')
    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    
    # Prepare features (matching your training script)
    X = dataset[['lastmonth_activity', 'lastyear_activity', 'number_of_employees']]
    
    # Calculate predictions
    predictions = model.predict(X).tolist()
    return predictions

##################Function to get summary statistics
def dataframe_summary():
    """
    Calculates mean, median, and std for each numeric column in finaldata.csv.
    """
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    numeric_df = df.select_dtypes(include=[np.number])
    
    summary_list = []
    for col in numeric_df.columns:
        summary_list.append(numeric_df[col].mean())
        summary_list.append(numeric_df[col].median())
        summary_list.append(numeric_df[col].std())
        
    return summary_list

##################Function to check for missing data
def missing_data():
    """
    Calculates the percentage of NA values for each column in the dataset.
    """
    df = pd.read_csv(os.path.join(dataset_csv_path, 'finaldata.csv'))
    
    # Calculate % of NA values for every column
    nas = list(df.isna().sum() / len(df))
    return nas

##################Function to get timings
def execution_time():
    """
    Times the execution of ingestion.py and training.py.
    """
    timings = []
    for script in ['ingestion.py', 'training.py']:
        starttime = timeit.default_timer()
        os.system(f"python {script}")
        timing = timeit.default_timer() - starttime
        timings.append(timing)
    return timings

##################Function to check dependencies
def outdated_packages_list():
    """
    Checks for outdated packages using pip list --outdated.
    """
    # Runs the terminal command and captures the output
    outdated = subprocess.check_output(['pip', 'list', '--outdated']).decode('utf-8')
    return outdated


if __name__ == '__main__':
    print("Predictions:", model_predictions())
    print("Summary Stats:", dataframe_summary())
    print("Missing Data (%):", missing_data())
    print("Execution Times:", execution_time())
    print("Outdated Packages:\n", outdated_packages_list())





    
