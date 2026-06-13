import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except:
    HDBSCAN_AVAILABLE = False

st.set_page_config(
    page_title="Insight-House | Customer Segmentation Engine",
    layout="wide"
)

st.title("🧠 Insight-House – Customer Segmentation Engine")

@st.cache_data
def load_data():
    return pd.read_csv("Wholesale customers data.csv")

data = load_data()

st.subheader("📊 Dataset Overview")
st.dataframe(data.head())

st.write("Shape:", data.shape)

st.subheader("📈 Statistical Summary")
st.dataframe(data.describe().T)

X = data.select_dtypes(include=[np.number])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])

st.sidebar.header("⚙️ Clustering Controls")

algo = st.sidebar.selectbox(
    "Choose Algorithm",
    ["K-Means", "DBSCAN", "GMM", "HDBSCAN"]
)

labels = None
model = None

if algo == "K-Means":
    k = st.sidebar.slider("Number of Clusters (k)", 2, 10, 3)
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X_scaled)

elif algo == "DBSCAN":
    eps = st.sidebar.slider("eps", 0.1, 5.0, 1.5)
    min_samples = st.sidebar.slider("min_samples", 2, 20, 5)

    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X_scaled)

elif algo == "GMM":
    k = st.sidebar.slider("Number of Components", 2, 10, 3)
    model = GaussianMixture(n_components=k, random_state=42)
    labels = model.fit_predict(X_scaled)

elif algo == "HDBSCAN":
    if HDBSCAN_AVAILABLE:
        min_cluster_size = st.sidebar.slider("min_cluster_size", 5, 50, 15)
        model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
        labels = model.fit_predict(X_scaled)
    else:
        st.error("HDBSCAN is not installed. Run: pip install hdbscan")

data["Cluster"] = labels
pca_df["Cluster"] = labels

st.subheader("📊 Cluster Evaluation")

if len(set(labels)) > 1 and -1 not in set(labels):
    sil = silhouette_score(X_scaled, labels)
    st.metric("Silhouette Score", round(sil, 3))
else:
    st.warning("Silhouette Score not available (noise/outliers detected or single cluster).")

st.subheader("🎨 Cluster Visualization (PCA 2D)")

fig = px.scatter(
    pca_df,
    x="PC1",
    y="PC2",
    color=pca_df["Cluster"].astype(str),
    title=f"{algo} Clustering Visualization",
    opacity=0.8
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("📌 Cluster Distribution")

cluster_counts = data["Cluster"].value_counts().reset_index()
cluster_counts.columns = ["Cluster", "Count"]

fig2 = px.bar(cluster_counts, x="Cluster", y="Count", text="Count")
st.plotly_chart(fig2, use_container_width=True)

st.subheader("🧾 Clustered Data Preview")
st.dataframe(data.head(20))

st.subheader("🧠 Automated Insights")

st.markdown(f"""
- Selected Algorithm: **{algo}**
- Total Clusters Found: **{len(set(labels))}**
- Noise Points (if any): **{list(labels).count(-1) if -1 in labels else 0}**
- PCA explains most variance in 2D projection for visualization
""")

st.success("Insight-House pipeline executed successfully 🚀")