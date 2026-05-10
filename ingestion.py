import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

# Load config.json and get input and output paths
with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = config['input_folder_path']
output_folder_path = config['output_folder_path']

def merge_multiple_dataframe():
    # 1. Initialize variables
    final_df = pd.DataFrame()
    ingested_files = []
    
    # Define absolute paths
    main_path = os.path.dirname(os.path.abspath(__file__))
    abs_input_path = os.path.join(main_path, input_folder_path)
    abs_output_path = os.path.join(main_path, output_folder_path)

    # 2. Check for datasets in the input folder
    if not os.path.exists(abs_input_path):
        print(f"Error: {abs_input_path} does not exist.")
        return

    filenames = os.listdir(abs_input_path)

    for each_filename in filenames:
        if each_filename.endswith(".csv"):
            path_to_file = os.path.join(abs_input_path, each_filename)
            current_df = pd.read_csv(path_to_file)
            
            # Combine data
            final_df = pd.concat([final_df, current_df], axis=0, ignore_index=True)
            ingested_files.append(each_filename)

    # 3. De-dupe
    final_df = final_df.drop_duplicates().reset_index(drop=True)

    # 4. Create the output directory if it doesn't exist
    if not os.path.exists(abs_output_path):
        os.makedirs(abs_output_path)

    # 5. Save the master CSV
    final_df.to_csv(os.path.join(abs_output_path, 'finaldata.csv'), index=False)

    # 6. Save the record of files
    with open(os.path.join(abs_output_path, 'ingestedfiles.txt'), "w") as f:
        for file in ingested_files:
            f.write(file + "\n")
    
    print(f"Success! Ingested {len(ingested_files)} files into {abs_output_path}")

if __name__ == '__main__':
    merge_multiple_dataframe()