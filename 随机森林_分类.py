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

data = pd.read_csv('creditcard.csv')
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
a = data[['Amount']]
data['Amount'] = scaler.fit_transform(data[['Amount']])
data = data.drop(['Time'], axis=1)

from sklearn.model_selection import train_test_split
X = data.drop('Class', axis=1)  # 删除cLass列，其余数据作为特征集
Y = data.Class
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=100)

# 组合训练集的标签和特征
x_train['Class'] = y_train
data_train = x_train

'''下采样解决样本不均衡的问题'''
position_eg = data_train[data_train['Class'] == 0]  # 获取到所有标签为0的数据
negative_eg = data_train[data_train['Class'] == 1]  # 获取到所有标签为1的数据
position_eg = position_eg.sample(len(negative_eg))  # sample表示随机从参数里面选择数据
data_c = pd.concat([position_eg, negative_eg])  # 将两个数据组合在一起

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
'''训练集试用下采样数据，测试使用原始数据进行预测'''
X = data_c.drop('Class', axis=1)  # 对data_c数据进行划分
y = data_c.Class

from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(
    n_estimators=100,
    max_features=0.8,
    random_state=0
)
rf.fit(X, y)

# 训练集自测
train_predicted = rf.predict(X)
from sklearn import metrics
print(metrics.classification_report(y, train_predicted, digits=9))
cm_plot(y, train_predicted).show()

# 测试集测试
test_predicted = rf.predict(x_test)
print(metrics.classification_report(y_test, test_predicted))
cm_plot(y_test, test_predicted).show()

# '''绘制特征重要程度排名'''
# import matplotlib.pyplot as plt
# importances = rf.feature_importances_
# im = pd.DataFrame(importances, columns=['importances'])
# clos = data.columns
# clos_1 = clos.values
# clos_2 = clos_1.tolist()
# clos = clos_2[0:-1]
# im['clos'] = clos
#
# im = im.sort_values(by=['importances'])
# index = range(len(im))
# plt.yticks(index, im.clos)
# plt.barh(index, im['importances'])
# plt.tight_layout()
# plt.show()

