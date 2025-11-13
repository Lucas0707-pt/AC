### imported Libraries
import pandas as pd
import importlib
import datetime
from matplotlib import pyplot as plt
from pprint import pprint
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits import mplot3d
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.cluster import DBSCAN
from sklearn.cluster import AgglomerativeClustering
import scipy.cluster.hierarchy as sch
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
import numpy as np

df = pd.read_csv('joined_files/final_dataset.csv')


#constants for running with different outcomes
#can be 2 or 3 cols
#use elbow when using kmeans for automatic cluster number
cols = ["loan_status","balance_mean","recent_balance"]
algorithm = "AgglomerativeClustering" #KMeans, DBSCAN, AgglomerativeClustering
elbow = False
silhouette = True
dendrogram = True
k_distance = False
normalized = True
linkage = "ward" #ward, complete, average, single
affinity = "euclidean" #euclidean, l1, l2, manhattan, cosine, precomputed. If linkage is ward, only euclidean is accepted.




'''
df.columns = ['frequency', 'disponent_account', 'client_gender', 'region',
       'no. of inhabitants', 'no. of municipalities with inhabitants < 499',
       'no. of municipalities with inhabitants 500-1999',
       'no. of municipalities with inhabitants 2000-9999',
       'no. of municipalities with inhabitants >10000', 'no. of cities',
       'ratio of urban inhabitants', 'average salary', 'unemploymant rate '95',
       'unemploymant rate '96', 'no. of enterpreneurs per 1000 inhabitants',
       'no. of commited crimes '95', 'no. of commited crimes '96', 'loan_id',
       'amount', 'duration', 'payments', 'loan_status', 'balance_min',
       'balance_max', 'balance_mean', 'recent_balance', 'account_age_at_loan',
       'client_age_at_loan']
'''

df = df[cols]

if normalized:
    scaler = MinMaxScaler()
    transf = scaler.fit_transform(df)
    df = pd.DataFrame(transf,index=df.index,columns=df.columns)

### Elbow method

k_range = range(1,10)
sse = []
for i in k_range:
    km = KMeans(n_clusters=i)
    km.fit(df)
    sse.append(km.inertia_)
if(elbow):
    plt.xlabel('Number of clusters')
    plt.ylabel('Sum of Squared Error (SSE)')
    plt.plot(k_range,sse)

kl = KneeLocator(
    range(1, 10), sse, curve="convex", direction="increasing"
)
print(kl.elbow)


if(k_distance):
    neigh = NearestNeighbors(n_neighbors=2)
    train_data_copy = df.copy()
    train_data_copy = df.copy()
    nbrs = neigh.fit(train_data_copy)
    distances, indices = nbrs.kneighbors(train_data_copy)

    # Plotting K-distance Graph
    distances = np.sort(distances, axis=0)
    distances = distances[:,1]


    plt.figure(figsize=(20,10))
    plt.plot(distances)
    plt.title('K-distance Graph',fontsize=20)
    plt.xlabel('Data Points sorted by distance',fontsize=14)
    plt.ylabel('Epsilon',fontsize=14)
    plt.savefig("kdistance" + cols[0] + "_" + cols[1] + ".png")
    plt.show()
    plt.clf()


if(silhouette):
    silhouette_coefficients = []

    #2 clusters min for silhouette coefficient
    for k in range(2, 10):
        kmeans = KMeans(n_clusters=k)
        kmeans.fit(df)
        score = silhouette_score(df, kmeans.labels_)
        silhouette_coefficients.append(score)
    
    plt.style.use("fivethirtyeight")
    plt.plot(range(2, 10), silhouette_coefficients)
    plt.xticks(range(2, 10))
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Coefficient")
    plt.show()
    plt.clf()

if(algorithm == "KMeans"):
    #clusters são o resultado da elbow technique
    kmeans = KMeans(kl.elbow) 
    y = kmeans.fit_predict(df)

if(algorithm == "DBSCAN"):
    dbscan = DBSCAN(eps=320, metric=affinity)
    y = dbscan.fit_predict(df)

if(dendrogram):
    #to check optimal number of clusters for hierarchical clustering
    dendrogram = sch.dendrogram(sch.linkage(df, method = 'ward')) # finding the optimal number of clusters using dendrogram
    plt.title('Dendrogram') # title of the dendrogram
    plt.show() # show the dendrogram 
    plt.clf()

if(algorithm == "AgglomerativeClustering"):
    cluster = AgglomerativeClustering(n_clusters=6, affinity=affinity, linkage=linkage)
    y = cluster.fit_predict(df)


### Creating a final dataframe with the cluster column
final_df = df.copy()
final_df["cluster"] = y




colors = ["r","g","b","y"]

if(len(cols) == 3):

    ax = plt.axes(projection='3d')

    for i in range(3):
        x = final_df[final_df["cluster"] == i][final_df.columns[0]]
        y = final_df[final_df["cluster"] == i][final_df.columns[1]]
        z = final_df[final_df["cluster"] == i][final_df.columns[2]]

        ax.scatter3D(x, y, z, marker="o", c=colors[i])
        if(algorithm == "KMeans"):
            ax.scatter3D(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],kmeans.cluster_centers_[:,2],c=kmeans.cluster_centers_[:,2],s=50)
        elif(algorithm == "AgglomerativeClustering"):
            #this is wrong
            ax.scatter3D(df[cols[0]],df[cols[1]],df[cols[2]],c=y[cols[1]],s=50)
        elif(algorithm == "DBSCAN"):
            ax.scatter3D(dbscan.components_[:,0],dbscan.components_[:,1],dbscan.components_[:,2],c=y,s=50)

        #ax.scatter3D(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],kmeans.cluster_centers_[:,2],color="Purple", marker="D",label="centroid")

    ax.set_xlabel(final_df.columns[0])
    ax.set_ylabel(final_df.columns[1])
    ax.set_zlabel(final_df.columns[2])

    
elif(len(cols) == 2):
    for i in range(3):
        x = final_df[final_df["cluster"] == i][final_df.columns[0]]
        y = final_df[final_df["cluster"] == i][final_df.columns[1]]
        z = final_df[final_df["cluster"] == i][final_df.columns[2]]

        plt.scatter(x, y, marker="o", c=colors[i])

        if(algorithm == "KMeans"):
            plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],c=kmeans.cluster_centers_[:,1],s=1000)
        elif(algorithm == "AgglomerativeClustering"):
            plt.scatter(df[cols[0]],df[cols[1]],c=df[cols[1]], s=1000)
            #plt.scatter(df[cols[0]], df[cols[1]], c=y)
        elif(algorithm == "DBSCAN"):
            plt.scatter(dbscan.components_[:,0],dbscan.components_[:,1],c=y,s=1000)

        #plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],color="Purple", marker="D",label="centroid")

    plt.xlabel(final_df.columns[0])
    plt.ylabel(final_df.columns[1])


plt.show()
plt.clf()
