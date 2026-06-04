import csv
import json

csv_file = 'forecast_data_modified.csv'
json_file = 'forecast_data.json'

with open(csv_file, mode='r', encoding='utf-8') as file:
    csv_reader = csv.DictReader(file)
    data = list(csv_reader)

with open(json_file, mode='w', encoding='utf-8') as file:
    json.dump(data, file, indent=4)

print("File JSON berhasil dibuat.")
