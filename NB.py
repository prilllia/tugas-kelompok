# =========================================================
# Program: Naive Bayes Classifier untuk Prediksi KPR Rumah
# Tools  : Visual Studio Code
# Author : boen cen cen
# =========================================================

# 1️⃣ Import Library
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2️⃣ Load Dataset
data = pd.read_csv(r"c:\Users\boenc\Downloads\KPR_house_purchase_data_example.csv")

# Lihat 5 data teratas
print("=== Contoh Data ===")
print(data.head())

# 3️⃣ Pisahkan fitur (X) dan label (y)
# Ganti 'Target' dengan nama kolom hasil klasifikasi pada dataset kamu
X = data.drop('Gender', axis=1)
y = data['Purchased']

# 4️⃣ Bagi data jadi training dan testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Inisialisasi dan latih model Naive Bayes
model = GaussianNB()
model.fit(X_train, y_train)

# 6️⃣ Prediksi data uji
y_pred = model.predict(X_test)

# 7️⃣ Evaluasi hasil
print("\n=== Akurasi Model ===")
print(f"{accuracy_score(y_test, y_pred)*100:.2f}%")

print("\n=== Confusion Matrix ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== Laporan Klasifikasi ===")
print(classification_report(y_test, y_pred))
