```
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# setup data
qb = pd.read_excel('C:/Users/erict/qb.xlsx')
qbrush = pd.read_excel('C:/Users/erict/qbrush.xlsx')
qb = qb.merge(qbrush, on=['Player', 'Tm'])
qb = qb.drop('Pos', axis=1)

# setup pipeline
scaler = StandardScaler()
pca = PCA(n_components=2)
pipeline = make_pipeline(scaler, pca)
new_features = pipeline.fit_transform(qb.iloc[:, 2:])

# plot the elbow
ks = range(1, 8)
inertias = []
for k in ks:
    # Create a KMeans instance with k clusters: model
    model = KMeans(n_clusters=k)

    # Fit model to samples
    model.fit(new_features)

    # Append the inertia to the list of inertias
    inertias.append(model.inertia_)

# Plot ks vs inertias
plt.plot(ks, inertias, '-o')
plt.xlabel('number of clusters, k')
plt.ylabel('inertia')
plt.xticks(ks)
plt.show()


# plot KMeans clusters
optimal_n_clusters = 3
model = KMeans(n_clusters=optimal_n_clusters)
model.fit(new_features)
plt.scatter(new_features[:,0], new_features[:,1], c=model.labels_)
for label, points in zip(qb.iloc[:, 0], new_features):
    plt.annotate(label, # this is the text
                 (points[0],points[1]), # this is the point to label
                 textcoords="offset points", # how to position the text
                 xytext=(0,5), # distance from text to points (x,y)
                 ha='center')
plt.show()
```
