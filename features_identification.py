import pandas as pd
df = pd.read_csv("train.csv" , low_memory = False)
target_classification = "Irrigation_Need"

numeric_features = df.select_dtypes(include=['int64','float64']).columns
categorical_features = df.select_dtypes(include=['object' , 'string']).columns

print("\nNUMERIC:", numeric_features)
print("\nCATEGORICAL:", categorical_features)
print("\nTARGET CLASSIFICATION:", target_classification)
print("\n")


