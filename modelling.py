import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sb
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score
from sklearn import metrics
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV

import warnings
warnings.filterwarnings('ignore')

def plot_search_results(grid, name):
    # Results from grid search
    results = grid.cv_results_
    means_test = results['mean_test_score']
    # Getting indexes of values per hyper-parameter
    masks = []
    masks_names = list(grid.best_params_.keys())
    for p_k, p_v in grid.best_params_.items():
        masks.append(list(results['param_'+p_k].data == p_v))

    params = grid.param_grid

    # Ploting results
    fig, ax = plt.subplots(1, len(params), sharex='none',
                           sharey='all', figsize=(20, 5))
    fig.suptitle('Score per parameter')
    fig.text(0.04, 0.5, 'MEAN SCORE', va='center', rotation='vertical')
    pram_preformace_in_best = {}
    for i, p in enumerate(masks_names):
        m = np.stack(masks[:i] + masks[i+1:])
        pram_preformace_in_best
        best_parms_mask = m.all(axis=0)
        best_index = np.where(best_parms_mask)[0]
        x = np.array(params[p])
        y = np.array(means_test[best_index])
        ax[i].plot(x, y, linestyle='--', marker='o', label='test')
        ax[i].set_xlabel(p.upper())

    plt.legend()
    plt.savefig("img/results/"+name+".png")


algorithms_elapsed_times = []
df = pd.read_csv(r'./joined_files/final_dataset.csv', sep=',')


X = df.drop('loan_status', 1)
y = df['loan_status']


#skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=40)

decision_tree_classifier = DecisionTreeClassifier()
start = time.time()


decision_tree_classifier.fit(X_train, y_train)
dtc_all_predictions = decision_tree_classifier.predict(X_test)
dtc_score = metrics.accuracy_score(y_test, dtc_all_predictions)
print(dtc_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)
print(f"Elapsed time: {elapsed_time}")

sort = decision_tree_classifier.feature_importances_.argsort()
x_data = []
y_data = []
temp = []
for i,j in zip(sorted(X.columns),decision_tree_classifier.feature_importances_[sort]):
    if j>0.001:
        x_data.append(i)
        y_data.append(j)
    else:
        temp.append(i)
plt.barh(x_data, y_data)
plt.xlabel("Decision Tree Feature Importance")
plt.savefig("img/feature_importance.png",bbox_inches='tight')
dtc_all_report = classification_report(
    y_test, dtc_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, dtc_all_predictions)}\n\nClassification report:\n {classification_report(y_test, dtc_all_predictions)}\n")
exit()
nn = MLPClassifier(max_iter=3000)
start = time.time()

nn.fit(X_train, y_train)
nn_all_predictions = nn.predict(X_test)
nn_score = metrics.accuracy_score(y_test, nn_all_predictions)
print(nn_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
nn_all_report = classification_report(
    y_test, nn_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, nn_all_predictions)}\n\nClassification report:\n {classification_report(y_test, nn_all_predictions)}\n")

svc = SVC()
start = time.time()

svc.fit(X_train, y_train)
svc_all_predictions = svc.predict(X_test)
svc_score = metrics.accuracy_score(y_test, svc_all_predictions)
print(svc_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
svc_all_report = classification_report(
    y_test, svc_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, svc_all_predictions)}\n\nClassification report:\n {classification_report(y_test, svc_all_predictions)}\n")

knn = KNeighborsClassifier()
start = time.time()

knn.fit(X_train, y_train)
knn_all_predictions = knn.predict(X_test)
knn_score = metrics.accuracy_score(y_test, knn_all_predictions)
print(knn_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
knn_all_report = classification_report(
    y_test, knn_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, knn_all_predictions)}\n\nClassification report:\n {classification_report(y_test, knn_all_predictions)}\n")

lr = LogisticRegression()
start = time.time()

lr.fit(X_train, y_train)
lr_all_predictions = lr.predict(X_test)
lr_score = metrics.accuracy_score(y_test, lr_all_predictions)
print(lr_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")

lr_all_report = classification_report(
    y_test, lr_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, lr_all_predictions)}\n\nClassification report:\n {classification_report(y_test, lr_all_predictions)}\n")

rf = RandomForestClassifier()
start = time.time()

rf.fit(X_train, y_train)
rf_all_predictions = rf.predict(X_test)
rf_score = metrics.accuracy_score(y_test, rf_all_predictions)
print(rf_score)
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
rf_all_report = classification_report(
    y_test, rf_all_predictions, output_dict=True)

print(
    f"Original dataset:\n Confusion matrix: \n{confusion_matrix(y_test, rf_all_predictions)}\n\nClassification report:\n {classification_report(y_test, rf_all_predictions)}\n")

vals = [dtc_score, nn_score, svc_score, knn_score, rf_score, lr_score]
labels = ["Decision Tree", "Neural Networks", "Support Vector",
          "K-Nearest Neighbour", "Random Forest", "Logistic Regression"]


fig = px.histogram(vals, x=labels, y=vals, color=labels, barmode="group", title="Algorithm comparision", labels={
    'x': 'Algorithms', 'color': 'Algorithms', 'y': 'Score'}, text_auto=True)
fig.update_layout(width=900, height=500, bargap=0.1)
fig.write_image("img/results/model_comparision.png")

dtc_param_grid = {'criterion': ['gini', 'entropy'],
                  'splitter': ['best', 'random'],
                  'max_depth': [1, 2, 3, 4, 5],
                  'max_features': [32, 37, 42, 47, 52, 57]}

dtc_grid_search = GridSearchCV(DecisionTreeClassifier(),
                               param_grid=dtc_param_grid,
                               cv=5,
                               verbose=3)
start = time.time()

dtc_grid_search.fit(X_train, y_train)
print('Best score: {}'.format(dtc_grid_search.best_score_))
print('Best parameters: {}'.format(dtc_grid_search.best_params_))
print('Best estimator: {}'.format(dtc_grid_search.best_estimator_))
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
dtc = dtc_grid_search.best_estimator_
dtc_prediction = dtc.predict(X_test)
best_report = classification_report(
    y_test, dtc_prediction, output_dict=True)

print("---  ---\n")
print(
    f"Improved original dataset\n Confusion matrix: \n{confusion_matrix(y_test, dtc_prediction)}\n\nClassification report:\n {classification_report(y_test, dtc_prediction)}\n")
plot_search_results(dtc_grid_search, "decision_tree")

knn_param_grid = {'n_neighbors': [15, 20, 25, 30, 35, 40, 45],
                  'weights': ['uniform', 'distance'],
                  'algorithm': ['ball_tree', 'kd_tree', 'brute', 'auto']}

knn_grid_search = GridSearchCV(KNeighborsClassifier(),
                               param_grid=knn_param_grid,
                               cv=5, verbose=4, n_jobs=-1)
start = time.time()

knn_grid_search.fit(X_train, y_train)
print('Best score: {}'.format(knn_grid_search.best_score_))
print('Best parameters: {}'.format(knn_grid_search.best_params_))
print('Best estimator: {}'.format(knn_grid_search.best_estimator_))
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
knn = knn_grid_search.best_estimator_
knn_prediction = knn.predict(X_test)
best_report = classification_report(
    y_test, knn_prediction, output_dict=True)

print("---  ---\n")
print(
    f"Improved original dataset\n Confusion matrix: \n{confusion_matrix(y_test, knn_prediction)}\n\nClassification report:\n {classification_report(y_test, knn_prediction)}\n")
plot_search_results(knn_grid_search, "knn")


rf_param_grid = {
    'n_estimators': [400, 600, 800],
    'max_features': ['auto', 'sqrt', 'log2'],
    'max_depth': [10, 12, 14],
    'criterion': ['gini', 'entropy']
}
rf_grid_search = GridSearchCV(
    RandomForestClassifier(), param_grid=rf_param_grid, cv=5)
start = time.time()

rf_grid_search.fit(X_train, y_train)
print('Best score: {}'.format(rf_grid_search.best_score_))
print('Best parameters: {}'.format(rf_grid_search.best_params_))
print('Best estimator: {}'.format(rf_grid_search.best_estimator_))
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
rf = rf_grid_search.best_estimator_
rf_prediction = rf.predict(X_test)
best_report = classification_report(y_test, rf_prediction, output_dict=True)
print("---  ---\n")
print(
    f"Improved original dataset\n Confusion matrix: \n{confusion_matrix(y_test, rf_prediction)}\n\nClassification report:\n {classification_report(y_test, rf_prediction)}\n")
plot_search_results(rf_grid_search, "random_forest")

lr_param_grid = {
    'C': [0.001, 0.1, 1, 10, 100, 1000],
    'penalty': ['none', 'l1', 'l2', 'elasticnet'],
    'solver': ['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga'],
    'multi_class': ['auto', 'ovr', 'multinomial'],
}
lr_grid_search = GridSearchCV(
    LogisticRegression(), param_grid=lr_param_grid, cv=5)
start = time.time()

lr_grid_search.fit(X_train, y_train)

print('Best score: {}'.format(lr_grid_search.best_score_))
print('Best parameters: {}'.format(lr_grid_search.best_params_))
print('Best estimator: {}'.format(lr_grid_search.best_estimator_))
end = time.time()
elapsed_time = end - start
algorithms_elapsed_times.append(elapsed_time)

print(f"Elapsed time: {elapsed_time}")
lr = lr_grid_search.best_estimator_
lr_prediction = lr.predict(X_test)
best_report = classification_report(
    y_test, lr_prediction, output_dict=True)

print("---  ---\n")
print(
    f"Improved original dataset\n Confusion matrix: \n{confusion_matrix(y_test, lr_prediction)}\n\nClassification report:\n {classification_report(y_test, lr_prediction)}\n")
plot_search_results(lr_grid_search, "logistic_regression")

vals = [dtc_grid_search.best_score_, knn_grid_search.best_score_,
        rf_grid_search.best_score_, lr_grid_search.best_score_]
labels = ["Decision Tree", "K-Nearest Neighbour",
          "Random Forest", "Logistic Regression"]

fig = px.histogram(vals, y=labels, x=vals, color=labels, barmode="group", title="Algorithm comparision", labels={
    'y': 'Algorithms', 'color': 'Algorithms', 'x': 'Score'}, orientation='h', text_auto=True)
fig.update_layout(width=900, height=500, bargap=0.1)
fig.write_image("img/results/model_comparision_grid.png")

algorithms = ["Decition Tree (default parameters)",
              "Neural Networks (default parameters)",
              "Support Vector Classifier (default parameters)",
              "K-Nearest Neighbour (default parameters)",
              "Random Forest (default parameters)",
              "Logistic Regression (default parameters)",
              "Decition Tree (Hyper-parameter Tuning)",
              "K-Nearest Neighbour (Hyper-parameter Tuning)",
              "Random Forest (Hyper-parameter Tuning)",
              "Logistic Regression (Hyper-parameter Tuning)"]

fig = go.Figure(data=[go.Table(header=dict(values=['Algorithm', 'Elapsed Time (s)']),
                               cells=dict(values=[algorithms, algorithms_elapsed_times]))
                      ])
fig.write_image("img/results/times.png")
