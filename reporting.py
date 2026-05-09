import pickle
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from diagnostics import model_predictions


###############Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
test_data_path = os.path.join(config['test_data_path'])
output_model_path = os.path.join(config['output_model_path'])



##############Function for reporting
def score_model():
    """
    Generates a confusion matrix plot using test data and saves it as a PNG.
    """
    # 1. Load test data for actual values
    test_df = pd.read_csv(os.path.join(test_data_path, 'testdata.csv'))
    y_actual = test_df['exited']
    
    # 2. Get predictions using the function from diagnostics.py
    y_pred = model_predictions(test_df)
    
    # 3. Calculate confusion matrix
    cm = metrics.confusion_matrix(y_actual, y_pred)
    
    # 4. Plot the confusion matrix
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    
    # 5. Save the plot
    plt.savefig(os.path.join(output_model_path, "confusionmatrix.png"))
    print(f"Confusion matrix saved to {output_model_path}")





if __name__ == '__main__':
    score_model()
