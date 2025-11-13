import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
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


df_train = pd.read_csv(r'./joined_files/final_dataset.csv', sep=',')
df_test = pd.read_csv(r'./joined_files/final_test.csv', sep=',')


X = df_train.drop('loan_status', 1)
test_ = df_test.drop(['loan_status'], axis=1)

y = df_train['loan_status']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=40)

# Oversampling
os = SMOTE(random_state=1)
os_inputs, os_labels = os.fit_resample(X_train, y_train)


rf_param_grid = {
    'n_estimators': [200, 400, 600, 800],
    'max_features': ['auto', 'sqrt', 'log2'],
    'max_depth': [10, 12, 14, 16],
    'criterion': ['gini', 'entropy']
}

rf_grid_search = GridSearchCV(RandomForestClassifier(
), param_grid=rf_param_grid, cv=5, scoring='roc_auc')
rf_grid_search.fit(os_inputs, os_labels)

print('Best score: {}'.format(rf_grid_search.best_score_))
print('Best parameters: {}'.format(rf_grid_search.best_params_))
print('Best estimator: {}'.format(rf_grid_search.best_estimator_))

rf = rf_grid_search.best_estimator_
rf_prediction_train = rf.predict(os_inputs)
rf_predictions_test = rf_grid_search.predict(X_test)
results = rf_grid_search.predict_proba(test_)
probabilities = [entry[0] for entry in results]


loan_ids_index = df_test["loan_id"]
data = {"Id": loan_ids_index, "Predicted": probabilities}
submission_df = pd.DataFrame(data)
submission_df = submission_df.groupby(["Id"]).mean()
submission_df.to_csv("submissions.csv")
