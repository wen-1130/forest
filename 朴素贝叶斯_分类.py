import pandas as pd
def cm_plot(y, yp):
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, yp)
    plt.matshow(cm, cmap=plt.cm.Blues)
    plt.colorbar()
    for x in range(len(cm)):
        for y_idx in range(len(cm)):
            plt.annotate(cm[x, y_idx], xy=(y_idx, x), horizontalalignment='center', verticalalignment='center')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plt

data = pd.read_csv('iris.csv', header=None)
data = data.drop(0, axis=1)

X_whole = data.drop(5, axis=1)
y_whole = data[5]

'''切分数据集'''
from sklearn.model_selection import train_test_split
x_train_w, x_test_w, y_train_w, y_test_w = train_test_split(X_whole, y_whole, test_size=0.2, random_state=0)

from sklearn.naive_bayes import MultinomialNB
classifier = MultinomialNB(alpha=1)
classifier.fit(x_train_w, y_train_w)

'''训练集测试'''
train_pred = classifier.predict(x_train_w)
from sklearn import metrics
print(metrics.classification_report(y_train_w, train_pred, digits=4))
cm_plot(y_train_w, train_pred).show()

# 测试集测试
test_pred = classifier.predict(x_test_w)
print(metrics.classification_report(y_test_w, test_pred, digits=4))
cm_plot(y_test_w, test_pred).show()