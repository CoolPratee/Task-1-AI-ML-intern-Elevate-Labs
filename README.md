# Titanic Data Cleaning & Preprocessing

## 📌 Objective
The objective of this project is to clean and prepare raw data for Machine Learning using the Titanic dataset.

---

## 🛠 Tools & Technologies
- Python
- Pandas
- NumPy
- Seaborn
- Matplotlib
- Scikit-learn

---

## 📊 Dataset
Titanic Dataset (CSV file)

---

## 🔄 Steps Performed

### 1. Data Exploration
- Loaded dataset using Pandas
- Checked data types, null values, and summary statistics

### 2. Handling Missing Values
- Filled missing values in 'Age' using mean
- Filled missing values in 'Embarked' using mode
- Dropped 'Cabin' column due to too many missing values

### 3. Encoding Categorical Variables
- Converted 'Sex' and 'Embarked' into numerical values using Label Encoding

### 4. Dropping Irrelevant Columns
- Removed 'Name', 'Ticket', and 'PassengerId' as they are not useful for prediction

### 5. Outlier Detection & Removal
- Used IQR (Interquartile Range) method to detect and remove outliers in 'Fare'

### 6. Feature Scaling
- Applied Standardization using StandardScaler on 'Age' and 'Fare'

### 7. Data Visualization
- Generated a correlation heatmap to understand relationships between features

---

## 📁 Output Files
- cleaned_titanic.csv → Cleaned dataset
- correlation_heatmap.png → Visualization of feature relationships

---

## 🚀 How to Run the Project

1. Make sure Python is installed
2. Install required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
