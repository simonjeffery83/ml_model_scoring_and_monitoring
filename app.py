from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import json
import os
from diagnostics import model_predictions, dataframe_summary, missing_data, execution_time, outdated_packages_list
from scoring import score_model

######################Set up variables for use in our script
app = Flask(__name__)
app.secret_key = '1652d576-484a-49fd-913a-6879acfa6ba4'

with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 

prediction_model = None


#######################Prediction Endpoint
@app.route("/prediction", methods=['POST','OPTIONS'])
def predict():        
    # Get the file path from the POST request body
    request_data = request.get_json()
    file_path = request_data.get('dataset_path')
    
    if not file_path or not os.path.exists(file_path):
        return jsonify({"error": "Invalid or missing file path"}), 400
    
    test_df = pd.read_csv(file_path)
    predictions = model_predictions(test_df)
    
    return jsonify({"predictions": predictions}), 200

#######################Scoring Endpoint
@app.route("/scoring", methods=['GET','OPTIONS'])
def get_scoring():
    f1_score = score_model()
    return jsonify({"f1_score": f1_score}), 200

#######################Summary Statistics Endpoint
@app.route("/summarystats", methods=['GET','OPTIONS'])
def get_summary_stats():
    # Returns the list of means, medians, and stds from diagnostics.py
    stats = dataframe_summary()
    return jsonify({"summary_statistics": stats}), 200

#######################Diagnostics Endpoint
@app.route("/diagnostics", methods=['GET','OPTIONS'])
def get_diagnostics():
    # Consolidates all diagnostic checks into one response
    exec_time = execution_time()
    na_list = missing_data()
    outdated = outdated_packages_list()
    
    return jsonify({
        "execution_time": exec_time,
        "missing_data": na_list,
        "outdated_packages": outdated
    }), 200

if __name__ == "__main__":    
    app.run(host='0.0.0.0', port=8000, debug=True, threaded=True)
