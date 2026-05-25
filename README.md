# X-IDS: Explainable Network Intrusion Detection System

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-blue?logo=numpy)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)
![Cybersecurity](https://img.shields.io/badge/Cybersecurity-Intrusion_Detection-darkgreen)

## 📌 Project Overview
X-IDS is an Explainable Network Intrusion Detection System designed to detect DDoS attacks from network traffic data.

The project uses a hybrid deep learning workflow to process network traffic, train an intrusion detection model, simulate live detection, and generate explainability reports for detected attacks.

## 🧠 System Architecture
The project follows a complete machine learning security pipeline:

* **Data Loading:** Loads network traffic data from a CSV dataset.
* **Preprocessing:** Cleans the dataset, handles invalid values, encodes labels, and prepares traffic sequences.
* **Model Training:** Builds and trains a hybrid intrusion detection model.
* **Live Detection:** Tests random network traffic samples and identifies potential DDoS attacks.
* **Explainability:** Generates SHAP-based explanation reports for detected attacks.
* **Evaluation:** Measures performance using accuracy, precision, recall, inference latency, and a confusion matrix.

## 🛠️ Technical Implementation

### **1. Data Processing**
The preprocessing pipeline includes:

* Header cleaning
* Handling infinity values
* Label encoding for benign and DDoS traffic
* Sequence generation for time-based traffic analysis
* Optional class balancing

### **2. Intrusion Detection**
The system classifies network traffic as either:

* **Benign Traffic**
* **DDoS Attack**

When an attack is detected, the program prints an alert and generates an explainability report.

### **3. Explainable AI**
The project uses SHAP explanations to improve model transparency by showing which features influenced the model’s prediction.

### **4. Performance Evaluation**
The system evaluates detection performance using:

* Accuracy
* Precision
* Recall
* Confusion Matrix
* Inference Latency

## 📊 Outputs
The project generates:

* Trained intrusion detection model
* Live detection alerts
* SHAP explanation HTML files
* Confusion matrix visualization
* Performance metrics in the terminal

## 📂 Project Structure

```text
X_IDS/
├── data/
├── models/
├── notebooks/
├── results/
├── src/
├── main.py
├── requirements.txt
└── README.md
