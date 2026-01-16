# Asteroid Landing Region Prediction using TabTransformer

This repository contains a machine learning project that applies a **transformer-based tabular deep learning model (TabTransformer)** to classify meteorite landing regions using NASA’s **Meteorite Landings** open dataset.

The project demonstrates how modern deep learning architectures can be applied to **real-world scientific tabular data** involving geospatial and physical features.

---

## 🛰️ Dataset

- **Source:** NASA Open Data Portal  
- **Dataset:** Meteorite Landings  
- **Link:** https://data.nasa.gov/dataset/meteorite-landings  

The dataset is curated by The Meteoritical Society and contains historical records of meteorite landings, including mass and geographic coordinates.

---

## 🔬 Problem Formulation

The original dataset does not contain predefined landing regions.  
To convert the task into a supervised learning problem:

1. Meteorite records were **cleaned and filtered** to retain valid numerical entries.
2. Geographic coordinates (latitude and longitude) were clustered using **K-Means** to define discrete landing regions.
3. The resulting clusters were treated as **region labels**, framing the problem as a **multi-class classification task**.

---

## 🧠 Model & Methodology

- **Model:** TabTransformer (via PyTorch Tabular)
- **Input Features:**
  - Meteorite mass (grams)
  - Latitude
  - Longitude
- **Target:** Region label (cluster-based)
- **Task:** Multi-class classification

The TabTransformer model learns contextual feature representations through self-attention mechanisms, enabling it to capture complex relationships within tabular scientific data.

---

## ⚙️ Training Details

- Train/Test split: 80/20  
- Optimizer: Default PyTorch Tabular optimizer  
- Epochs: 5 (demonstration-focused training)  
- Batch size: 1024  

Model evaluation was performed on held-out test data, and prediction probabilities were generated for each region.

---

## 📈 Results

- Successfully trained a transformer-based model on structured scientific data
- Generated region-wise prediction probabilities for unseen meteorite records
- Demonstrated feasibility of transformer architectures for **geospatial tabular classification**

---

## 🛠️ Tools & Technologies

- Python  
- PyTorch Tabular  
- TabTransformer  
- Scikit-learn  
- Pandas, NumPy  
- Google Colab  

---

## 🎯 Learning Outcomes

- Applying **deep learning transformers** to tabular data
- Feature engineering for scientific datasets
- Converting unsupervised clustering outputs into supervised labels
- Training and evaluating classification models on real-world data

## 📁 Repository Structure

