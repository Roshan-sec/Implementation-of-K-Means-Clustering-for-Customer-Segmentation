# Implementation-of-K-Means-Clustering-for-Customer-Segmentation

## AIM:
To write a program to implement the K Means Clustering for Customer Segmentation.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1.Initialize K cluster centroids randomly from the dataset.

2.Assign each customer to the nearest centroid based on distance (e.g., Euclidean).

3.Recalculate centroids as the mean of all assigned points in each cluster.

4.Repeat assignment and centroid update until centroids do not change.

5.Output final clusters representing customer segments.

## Program:
```
/*
Program to implement the K Means Clustering for Customer Segmentation.
Developed by:Roshan.P
RegisterNumber:212225240123
*/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------
# 1. Load the dataset
# ---------------------------------------
df = pd.read_csv("Mall_Customers.csv")  # UPDATE PATH IF NEEDED
print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
display(df.head())

# ---------------------------------------
# 2. Check info and missing values
# ---------------------------------------
print("\nDataset Info:")
display(df.info())
print("\nMissing Values:")
display(df.isnull().sum())

# ---------------------------------------
# 3. Select features for clustering
# Using Income & Spending Score
# ---------------------------------------
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

print("\nFeatures Used:", features)

# ---------------------------------------
# 4. Standardize the data
# ---------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------
# 5. Elbow Method to choose k
# ---------------------------------------
inertia = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(K_range, inertia, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia / SSE")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

# ---------------------------------------
# 6. Silhouette Scores
# ---------------------------------------
sil_scores = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

plt.figure(figsize=(6,4))
plt.plot(range(2, 11), sil_scores, marker='o', color="orange")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Method")
plt.grid(True)
plt.show()

# ---------------------------------------
# 7. Apply KMeans (Choose k=5 by elbow)
# ---------------------------------------
k_final = 5
kmeans = KMeans(n_clusters=k_final, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster_labels
print("\nCluster Counts:")
print(df["Cluster"].value_counts())

# ---------------------------------------
# 8. Cluster Centers in original units
# ---------------------------------------
centers_scaled = kmeans.cluster_centers_
centers_original = scaler.inverse_transform(centers_scaled)

centers_df = pd.DataFrame(centers_original, columns=features)
centers_df["Cluster"] = range(k_final)

print("\nCluster Centers (Original Values):")
display(centers_df.round(2))

# ---------------------------------------
# 9. Visualization of Clusters
# ---------------------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="tab10",
    s=70
)

# Show cluster centers
plt.scatter(
    centers_df["Annual Income (k$)"],
    centers_df["Spending Score (1-100)"],
    s=250,
    c="black",
    marker="X",
    label="Centroids"
)

plt.title("Customer Segmentation using K-Means (k=5)")
plt.legend()
plt.grid(True)
plt.show()

```

## Output:
<img width="635" height="377" alt="Screenshot 2026-08-22 153246" src="https://github.com/user-attachments/assets/6a05d1dc-667d-49c7-8e2f-cd614f0fbf56" />
<img width="481" height="394" alt="Screenshot 2026-08-22 153257" src="https://github.com/user-attachments/assets/db742153-0471-49e4-8a7d-430d3619dd87" />
<img width="671" height="400" alt="Screenshot 2026-08-22 153308" src="https://github.com/user-attachments/assets/0aa43742-b3bc-4999-9705-1829bb12c763" />
<img width="651" height="393" alt="Screenshot 2026-08-22 153318" src="https://github.com/user-attachments/assets/7e15f7c8-5e0b-4ca2-9990-fd0739469af9" />
<img width="504" height="390" alt="Screenshot 2026-08-22 153325" src="https://github.com/user-attachments/assets/a1351059-54f6-47aa-99e1-8ebbceb8d183" />
<Figure size 800x600 with 1 Axes><img width="695" height="545" alt="image" src="https://github.com/user-attachments/assets/56db73c2-1591-4733-b72b-57b3c1b0875d" />



## Result:
Thus the program to implement the K Means Clustering for Customer Segmentation is written and verified using python programming.
