from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017")

db = client["crowd_detection"]

config_collection = db["config"]

data = list(config_collection.find())

for item in data:
    item["_id"] = str(item["_id"])
    print(item)