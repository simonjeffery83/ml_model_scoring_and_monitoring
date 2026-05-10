import requests
import json
import os

with open('config.json', 'r') as f:
    config = json.load(f)

#Specify a URL that resolves to your workspace
# Specify the URL that resolves to your workspace (Flask default is port 8000 or 5000)
URL = "http://127.0.0.1:8000"



# #Call each API endpoint and store the responses
# response1 = #put an API call here
# response2 = #put an API call here
# response3 = #put an API call here
# response4 = #put an API call here

# #combine all API responses
# responses = #combine reponses here

# #write the responses to your workspace


# Note: We pass the test data path as a parameter
test_data_location = "testdata/testdata.csv"
response1 = requests.post(f"{URL}/prediction", json={'dataset_path': test_data_location}).text

# 2. Call the /scoring endpoint
response2 = requests.get(f"{URL}/scoring").text

# 3. Call the /summarystats endpoint
response3 = requests.get(f"{URL}/summarystats").text

# 4. Call the /diagnostics endpoint
response4 = requests.get(f"{URL}/diagnostics").text

# Combine all API responses into a single string
responses = f"--- API CALL REPORt ---\n\n" \
            f"PREDICTIONS:\n{response1}\n\n" \
            f"SCORING (F1):\n{response2}\n\n" \
            f"SUMMARY STATISTICS:\n{response3}\n\n" \
            f"DIAGNOSTICS:\n{response4}"

# Write the combined responses to apireturns.txt
output_path = os.path.join(config['output_model_path'], 'apireturns.txt')
with open(output_path, 'w') as f:
    f.write(responses)

print(f"API calls completed. Responses saved to {output_path}")



