# 🩺 Diabetes Prediction Web App

A machine learning-powered web application that predicts the risk of diabetes based on medical input data. Built with **Python**, **Scikit-learn**, and **Streamlit**.

![Diabetes Prediction Banner](app/image.jpg)

---

## 📌 Project Overview

This project uses the **Pima Indians Diabetes Dataset** to train multiple ML models and deploy the best one as an interactive web app. Users can enter their medical details and instantly get a diabetes risk prediction with probability score.

---

## 📁 Project Structure

```
diabetes_prediction/
│
├── 📁 app/
│   ├── webapp.py               # Streamlit web application
│   └── image.jpg               # Banner image for the web app
│
├── 📁 data/
│   └── diabetes.csv            # Pima Indians Diabetes Dataset
│
├── 📁 models/
│   ├── diabetes_model.pkl      # Saved trained Random Forest model
│   └── scaler.pkl              # Saved StandardScaler
│
├── 📁 notebooks/
│   ├── all.ipynb               # Full ML pipeline notebook
│   └── RF.ipynb                # Random Forest experimentation notebook
│
├── 📁 results/
│   ├── accuracy_report.png              # Classification report & accuracy
│   ├── confusion_matrix.png             # Random Forest confusion matrix
│   ├── roc_curve.png                    # ROC Curve (AUC = 0.896)
│   ├── feature_correlation_heatmap.png  # Feature correlation heatmap
│   └── feature_boxplots.png             # Diabetic vs Non-Diabetic comparison
│
├── 📁 src/
│   └── diabetes_prediction.py  # ML training script (all models)
│
├── 📄 README.md
├── 📄 requirements.txt
└── 📄 .gitignore
```

---

## 🧠 Models Used

| Model | Description |
|-------|-------------|
| Logistic Regression | Baseline linear classifier |
| Support Vector Machine (SVM) | Linear kernel SVM |
| Random Forest ✅ | Best performing model — saved & deployed |

---

## 📈 Model Performance (Random Forest)

| Metric | Score |
|--------|-------|
| Accuracy | **82.50%** |
| AUC-ROC | **0.8956** |
| Precision (avg) | 0.83 |
| Recall (avg) | 0.82 |
| F1-Score (avg) | 0.82 |

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

### ROC Curve
![ROC Curve](results/roc_curve.png)

### Feature Correlation Heatmap
![Heatmap](results/feature_correlation_heatmap.png)

### Feature Comparison: Diabetic vs Non-Diabetic
![Boxplots](results/feature_boxplots.png)

---

## 🖥️ Web App Features

- 🔢 Input fields for all 8 medical attributes
- 📊 Real-time diabetes risk prediction with probability score
- 🎨 Custom-styled UI with color-coded results (green = low risk, red = high risk)
- 🔄 Reset button to clear all inputs

---

## 📊 Input Features

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration (mg/dL) |
| Blood Pressure | Diastolic blood pressure (mm Hg) |
| Skin Thickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| Diabetes Pedigree Function | Diabetes likelihood based on family history |
| Age | Age in years |

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/anantrathi27/diabetes_prediction.git
cd diabetes_prediction
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Model (Optional — pre-trained model included)

```bash
python src/diabetes_prediction.py
```

### 5. Run the Web App

```bash
streamlit run app/webapp.py
```

Then open your browser at `http://localhost:8501`

---

## 🛠️ Tech Stack

- **Python 3.x**
- **Pandas & NumPy** — Data processing
- **Scikit-learn** — ML models & preprocessing
- **Matplotlib & Seaborn** — Data visualization
- **Streamlit** — Web application framework
- **Joblib** — Model serialization

---

## 📄 Dataset

- **Source:** [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Samples:** 768 patients
- **Features:** 8 medical attributes
- **Target:** Binary (0 = No Diabetes, 1 = Diabetes)

---

## ⚠️ Disclaimer

This tool is for **educational purposes only** and is **not a substitute for professional medical advice**. Always consult a qualified healthcare provider for medical decisions.

---

## 🙋‍♂️ Author

**ANANT RATHI**
- GitHub: [@anantrathi27](https://github.com/anantrathi27)
- LinkedIn: [anant rathi](https://www.linkedin.com/in/anant-rathi-2349a52b7/)

---

## 📃 License

This project is licensed under the [MIT License](LICENSE).
