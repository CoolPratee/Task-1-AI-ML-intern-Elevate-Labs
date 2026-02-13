# ==========================================
# TITANIC DATA CLEANING & PREPROCESSING
# ==========================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler

print("Loading dataset...")

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

print("\nInitial Data:")
print(df.head())

# ==========================================
# DATA EXPLORATION
# ==========================================

print("\nData Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

print("\nHandling missing values...")

# Fill Age with mean
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Fill Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin column (too many missing values)
if 'Cabin' in df.columns:
    df = df.drop(columns=['Cabin'])

# ==========================================
# ENCODE CATEGORICAL VARIABLES
# ==========================================

print("\nEncoding categorical variables...")

le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'])
df['Embarked'] = le.fit_transform(df['Embarked'])

# ==========================================
# DROP IRRELEVANT COLUMNS
# ==========================================

print("\nDropping unnecessary columns...")

columns_to_drop = ['Name', 'Ticket', 'PassengerId']

for col in columns_to_drop:
    if col in df.columns:
        df = df.drop(columns=[col])

# ==========================================
# OUTLIER DETECTION & REMOVAL
# ==========================================

print("\nRemoving outliers using IQR method...")

Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['Fare'] >= Q1 - 1.5 * IQR) & (df['Fare'] <= Q3 + 1.5 * IQR)]

# ==========================================
# FEATURE SCALING
# ==========================================

print("\nApplying Standardization...")

scaler = StandardScaler()

df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# ==========================================
# FINAL OUTPUT
# ==========================================

print("\nFinal Cleaned Data:")
print(df.head())

print("\nFinal Missing Values:")
print(df.isnull().sum())

# ==========================================
# SAVE CLEANED DATA
# ==========================================

df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned dataset saved as 'cleaned_titanic.csv'")

# ==========================================
# VISUALIZATION (OPTIONAL)
# ==========================================

print("\nGenerating correlation heatmap...")

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.savefig("correlation_heatmap.png")

print("Heatmap saved as 'correlation_heatmap.png'")

print("\nTask Completed Successfully!")
