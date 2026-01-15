import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

data = pd.read_csv("dataset.csv")
X = data[['Age', 'AnnualIncome', 'SpendingScore']]
X_scaled = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_scaled)
data['Cluster'] = kmeans.labels_
print(data[['Age', 'AnnualIncome', 'SpendingScore', 'Cluster']])

