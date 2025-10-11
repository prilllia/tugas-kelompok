# ⿡ Import Library
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ⿢ Load Dataset
data = pd.read_csv(r"c:\Users\boenc\Downloads\KPR_house_purchase_data_example.csv")

# Lihat 5 data teratas
print("==== Contoh Data ====")
print(data.head())


