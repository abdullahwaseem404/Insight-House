# 🧠 Insight-House – Customer Segmentation Engine

Insight-House is an interactive machine learning dashboard that performs advanced customer segmentation using multiple clustering algorithms and visualizes results in real time.

---

## 🚀 Features

* 📊 Upload and explore customer datasets
* 🧠 Multiple clustering algorithms:
  * K-Means
  * DBSCAN
  * Gaussian Mixture Models (GMM)
  * HDBSCAN
* 📉 Automatic feature scaling (StandardScaler)
* 🔍 Dimensionality reduction using PCA
* 📈 Interactive visualizations with Plotly
* 📊 Cluster evaluation using Silhouette Score
* ⚡ Real-time parameter tuning via Streamlit sidebar

---

## 🧠 Algorithms Used

### 🔹 K-Means

* Partition-based clustering
* Requires predefined number of clusters (k)

### 🔹 DBSCAN

* Density-based clustering
* Detects noise/outliers automatically

### 🔹 Gaussian Mixture Model (GMM)

* Probabilistic clustering
* Soft clustering (data points can belong to multiple clusters)

### 🔹 HDBSCAN

* Hierarchical density-based clustering
* Automatically determines cluster structure

---

## 🛠️ Installation

```bash id="cmdA"
git clone https://github.com/abdullahwaseem404/Insight-House.git
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash id="cmdB"
streamlit run app.py
```

---

## 🎯 How It Works

1. Dataset is loaded and displayed
2. Numerical features are scaled using StandardScaler
3. PCA reduces data to 2D for visualization
4. User selects clustering algorithm and parameters
5. Model assigns clusters to customers
6. Results are visualized using interactive charts

---

## 📈 Outputs

* 🎨 PCA-based cluster visualization
* 📊 Cluster distribution bar chart
* 🧾 Clustered dataset preview
* 🧠 Automated insights summary
* 📏 Silhouette score for evaluation

---
