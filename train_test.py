import sklearn.model_selection
import sklearn.linear_model
import sklearn.metrics
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

'''
# Read in the data
df = pd.read_csv('transformed_files/loan_dev.csv')
# Split the data into training and testing sets
train, test = sklearn.model_selection.train_test_split(df, test_size=0.2)
# Classify the data
train_class = train['status']
test_class = test['status']
# Drop the class column from the data
train = train.drop('status', axis=1)
test = test.drop('status', axis=1)
# Train the model
model = sklearn.linear_model.LogisticRegression()
model.fit(train, train_class)
# Test the model
predictions = model.predict(test)
# Print the results
print(sklearn.metrics.classification_report(test_class, predictions))
print(sklearn.metrics.confusion_matrix(test_class, predictions))
# Plot the results
sklearn.metrics.plot_confusion_matrix(model, test, test_class)
plt.show()
'''

#Read file loan+acc+dist.csv
df = pd.read_csv('./joined_files/final_with_card_with_dummies.csv')
#df = pd.read_csv('final_with_card_without_dummies.csv')
#df = pd.read_csv('final_with_card_with_dummies.csv')
#df = pd.read_csv('final_without_card_without_dummies.csv')
df.info()
#Split the data into training and testing sets
train, test = sklearn.model_selection.train_test_split(df, test_size=0.2)
#Classify the data
train_class = train['loan_status']
test_class = test['loan_status']
#Drop the class column from the data
train = train.drop('loan_status', axis=1)
test = test.drop('loan_status', axis=1)
#Train the model
model = sklearn.linear_model.LogisticRegression()
model.fit(train, train_class)
#Test the model
predictions = model.predict(test)
#Print the results
print(sklearn.metrics.classification_report(test_class, predictions))
print(sklearn.metrics.confusion_matrix(test_class, predictions))
#Plot the results
sklearn.metrics.plot_confusion_matrix(model, test, test_class)
plt.show()

#Decision Tree

import sklearn.tree

model = sklearn.tree.DecisionTreeClassifier()
model.fit(train, train_class)
predictions = model.predict(test)
print(sklearn.metrics.classification_report(test_class, predictions))
print(sklearn.metrics.confusion_matrix(test_class, predictions))
sklearn.metrics.plot_confusion_matrix(model, test, test_class)
plt.show()





