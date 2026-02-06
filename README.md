# 🛒 Insight-House
# Wholesale Customers Segmentation Dashboard

An interactive **Streamlit dashboard** that compares **K-Means** and **K-Medoids** clustering techniques for customer segmentation using the Wholesale Customers dataset.

Working Demo : https://youtu.be/CBDUrheYmoQ

## 🚀 Features
- Interactive data exploration and visualization
- Data standardization using StandardScaler
- Customer segmentation using:
  - K-Means
  - K-Medoids
- PCA-based 2D cluster visualization
- Correlation heatmap for feature analysis
- Elbow method comparison for optimal cluster selection

## 🧠 Clustering Workflow
1. Load and explore the dataset
2. Standardize numerical features
3. Apply K-Means and K-Medoids clustering
4. Reduce dimensionality using PCA
5. Visualize and compare clustering results
6. Analyze optimal cluster count using the Elbow method

## 🎨 Visualizations Included
- Correlation matrix heatmap
- Cluster assignments
- K-Means vs K-Medoids PCA scatter plots
- Elbow method inertia comparison

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Scikit-learn-Extra
- Streamlit
- Matplotlib
- Seaborn

## ▶️ How to Run
1. Clone the repository:
```bash
git clone https://github.com/abdullahwaseem404/Insight-House.git
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Run the Streamlit app:
```bash
streamlit run app.py
```

## 💡 Use Cases

* Customer segmentation analysis
* Comparing clustering algorithms
* Unsupervised learning demonstrations
* Business intelligence dashboards
