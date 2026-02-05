import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Wholesale Customers Clustering",
    layout="wide"
)

st.title("🛒 Wholesale Customers Segmentation")
st.write("Visualization of K-Means vs K-Medoids Clustering Analysis")

@st.cache_data
def load_data():
    return pd.read_csv("Wholesale customers data.csv")

data = load_data()

st.subheader("📊 Dataset Overview")
st.write("Shape:", data.shape)
st.dataframe(data.head())

st.subheader("📈 Summary Statistics")
st.dataframe(data.describe().T)

st.subheader("🔗 Correlation Matrix")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

X = data.select_dtypes(include=[np.number])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("Data standardized successfully!")

k = 3  

kmeans = KMeans(n_clusters=k, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

kmedoids = KMedoids(n_clusters=k, random_state=42, method="pam")
kmedoids_labels = kmedoids.fit_predict(X_scaled)

data["KMeans_Cluster"] = kmeans_labels
data["KMedoids_Cluster"] = kmedoids_labels

st.subheader("🧠 Clustering Results (first 10 rows)")
st.dataframe(data.head(10))

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

st.subheader("🎨 K-Means Clusters (2D PCA)")
fig1, ax1 = plt.subplots(figsize=(8, 6))
scatter = ax1.scatter(X_pca[:,0], X_pca[:,1], c=kmeans_labels, cmap='viridis', s=50)
ax1.set_xlabel("PCA 1")
ax1.set_ylabel("PCA 2")
ax1.set_title("K-Means Clustering (2D PCA)")
plt.colorbar(scatter, ax=ax1, label='Cluster')
st.pyplot(fig1)

st.subheader("🎨 K-Medoids Clusters (2D PCA)")
fig2, ax2 = plt.subplots(figsize=(8, 6))
scatter2 = ax2.scatter(X_pca[:,0], X_pca[:,1], c=kmedoids_labels, cmap='coolwarm', s=50)
ax2.set_xlabel("PCA 1")
ax2.set_ylabel("PCA 2")
ax2.set_title("K-Medoids Clustering (2D PCA)")
plt.colorbar(scatter2, ax=ax2, label='Cluster')
st.pyplot(fig2)

st.subheader("📉 Elbow Method Comparison")
inertia_kmeans = []
inertia_kmedoids = []
K_range = range(2, 11)

for i in K_range:
    inertia_kmeans.append(KMeans(n_clusters=i, random_state=42).fit(X_scaled).inertia_)
    inertia_kmedoids.append(KMedoids(n_clusters=i, random_state=42).fit(X_scaled).inertia_)

fig3, ax3 = plt.subplots(figsize=(10,5))
ax3.plot(K_range, inertia_kmeans, marker='o', label="K-Means")
ax3.plot(K_range, inertia_kmedoids, marker='o', label="K-Medoids")
ax3.set_xlabel("Number of Clusters (k)")
ax3.set_ylabel("Inertia")
ax3.set_title("Elbow Method Comparison")
ax3.legend()
ax3.grid(True)
st.pyplot(fig3)

st.success("Visualization complete!")