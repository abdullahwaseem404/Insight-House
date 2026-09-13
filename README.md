# 🧠 Insight-House – Customer Segmentation Engine

Insight-House is an interactive machine learning dashboard that performs customer segmentation using multiple clustering algorithms and provides real-time visual analysis of customer groups.

## 🚀 Features

* 📊 Customer dataset exploration and statistical analysis
* 🧠 Multiple clustering algorithms:

  * K-Means
  * DBSCAN
  * Gaussian Mixture Models (GMM)
  * HDBSCAN
* 📉 Automatic feature scaling using StandardScaler
* 🔍 PCA-based dimensionality reduction
* 📈 Interactive visualizations with Plotly
* 📊 Cluster evaluation using Silhouette Score
* ⚙️ Real-time clustering parameter tuning
* 🌐 Interactive Streamlit dashboard
* 🧾 Clustered customer data preview

## 🧠 Algorithms Used

### 🔹 K-Means

* Partition-based clustering
* Requires a predefined number of clusters
* Effective for identifying distinct customer groups

### 🔹 DBSCAN

* Density-based clustering
* Detects noise and outliers automatically
* Does not require a predefined number of clusters

### 🔹 Gaussian Mixture Model

* Probabilistic clustering approach
* Uses soft clustering to model customer groups

### 🔹 HDBSCAN

* Hierarchical density-based clustering
* Automatically identifies cluster structure
* Handles noise and irregular cluster shapes

## 🛠️ Installation

```bash
git clone https://github.com/abdullahwaseem404/Insight-House.git
pip install -r requirements.txt
```

## ▶️ Run the App

```bash
streamlit run app.py
```

## 🎯 How It Works

1. 📂 Load and explore the customer dataset
2. 🔢 Select numerical features
3. ⚖️ Scale features using StandardScaler
4. 📉 Reduce dimensions using PCA
5. 🧠 Select and configure a clustering algorithm
6. 👥 Assign customers to clusters
7. 📊 Evaluate and visualize clustering results

## 📈 Outputs

* 🎨 PCA-based cluster visualization
* 📊 Cluster distribution chart
* 🧾 Clustered customer dataset
* 📏 Silhouette Score
* 🧠 Automated clustering insights
---
