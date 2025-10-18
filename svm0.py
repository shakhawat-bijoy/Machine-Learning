
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn import metrics

iris = datasets.load_iris()
df = pd.DataFrame(data= np.c_[iris['data'], iris['target']], columns= iris['feature_names'] + ['target'])
print(df.head())

print(df["target"].value_counts())

sns.FacetGrid(df, hue="target",height=8).map(plt.scatter, "petal length (cm)", "petal width (cm)").add_legend()
plt.show()

# training SVM model to the data
from sklearn import svm
model = svm.SVC(kernel='linear', C=0.1)
model.fit(iris.data, iris.target)

print(model.score(iris.data, iris.target))

# make predictions
expected = iris.target
predicted = model.predict(iris.data)

# summarize the fit of the model
print(metrics.classification_report(expected, predicted))
print(metrics.confusion_matrix(expected, predicted))


