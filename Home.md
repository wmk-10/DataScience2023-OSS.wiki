# 1. SVM + Robust Scaling - Accuracy: 0.596
### Input
```ruby
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

#Apply MinMaxScaler
min_max_scaler = MinMaxScaler()
X_min_max = min_max_scaler.fit_transform(X)

#Apply RobustScaler
robust_scaler = RobustScaler()
X_robust = robust_scaler.fit_transform(X)

#Random Forest with MinMaxScaled data
rf = RandomForestClassifier()
rf_min_max_accuracy_scores = cross_val_score(rf, X_min_max, y_grade, cv=k)
rf_min_max_y_pred = cross_val_predict(rf, X_min_max, y_grade, cv=k)
print("Random Forest (MinMaxScaled) Accuracy scores:", rf_min_max_accuracy_scores)
print("Random Forest (MinMaxScaled) Mean accuracy:", np.mean(rf_min_max_accuracy_scores))

#Random Forest with RobustScaled data
rf_robust_accuracy_scores = cross_val_score(rf, X_robust, y_grade, cv=k)
rf_robust_y_pred = cross_val_predict(rf, X_robust, y_grade, cv=k)
print("Random Forest (RobustScaled) Accuracy scores:", rf_robust_accuracy_scores)
print("Random Forest (RobustScaled) Mean accuracy:", np.mean(rf_robust_accuracy_scores))

#SVM with MinMaxScaled data
svc = SVC()
svc_min_max_accuracy_scores = cross_val_score(svc, X_min_max, y_grade, cv=k)
svc_min_max_y_pred = cross_val_predict(svc, X_min_max, y_grade, cv=k)
print("SVM (MinMaxScaled) Accuracy scores:", svc_min_max_accuracy_scores)
print("SVM (MinMaxScaled) Mean accuracy:", np.mean(svc_min_max_accuracy_scores))

#SVM with RobustScaled data
svc_robust_accuracy_scores = cross_val_score(svc, X_robust, y_grade, cv=k)
svc_robust_y_pred = cross_val_predict(svc, X_robust, y_grade, cv=k)
print("SVM (RobustScaled) Accuracy scores:", svc_robust_accuracy_scores)
print("SVM (RobustScaled) Mean accuracy:", np.mean(svc_robust_accuracy_scores))
```

### Output
```
Random Forest (MinMaxScaled) Accuracy scores: [0.57918106 0.58425857 0.5780903  0.58894646 0.57463607]
Random Forest (MinMaxScaled) Mean accuracy: 0.5810224929160747
Random Forest (RobustScaled) Accuracy scores: [0.57893439 0.59018011 0.57932396 0.58869973 0.57685665]
Random Forest (RobustScaled) Mean accuracy: 0.5827989669683794
SVM (MinMaxScaled) Accuracy scores: [0.5952146  0.60004935 0.59462127 0.59536146 0.59092031]
SVM (MinMaxScaled) Mean accuracy: 0.5952333967627504
SVM (RobustScaled) Accuracy scores: [0.59620128 0.59955588 0.59955588 0.59610165 0.59067358]
SVM (RobustScaled) Mean accuracy: 0.5964176559939459

Accuracy scores: [0.57671436 0.582038   0.57414261 0.57241549 0.5788305 ]
```

***

# 2. bagging(n_estimators=11) + knn(n_neighbors=108) - Accuracy: 0.594
### Input
```
We thought visualization wasn’t the goal, so we modified n_components 0.3 → 0.95

1.
Decision Tree : max_depth = 7
k-fold : 5
Mean accuracy : 0.5858089246930563
F1 score : 0.59

2.
Decision Tree : max_depth = 7
bagging : Decision Tree : n_estimators=10
Accuracy: 0.5688209176122349
F1 score : 0.57

3.
xgboost
params = {
    'objective': 'multi:softmax',
    'num_class': 3,
    'eval_metric': 'logloss',  # set evaluation metrics
    'max_depth': 7,  # maximum depth of the tree
    'eta': 0.1,  # learning rate
    'gamma': 0.1  # Minimum loss reduction value for tree node segmentation
}
Accuracy : 0.588307844104588
f1-score : 0.59

4.
xgboost
params = {
    'objective': 'multi:softmax',
    'num_class': 3,
    'eval_metric': 'logloss',  # set evaluation metrics
    'max_depth': 15,  # maximum depth of the tree
    'eta': 0.005,  # learning rate
    'gamma': 0.1  # Minimum loss reduction value for tree node segmentation
}
Accuracy: 0.576221016280217
0.58

5.
bagging(n_estimators=11) + knn(n_neighbors=101)
Accuracy: 0.5917612234829798
f1 score : 0.59

6.
bagging(n_estimators=11) + knn(n_neighbors=110)
Accuracy: 0.594
f1 score : 0.59

7.
bagging(n_estimators=11) + knn(n_neighbors=108)
Accuracy: 0.5947212629501727
f1 score : 0.59

8.
voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7))
Accuracy: 0.5932412432165762
f1 score : 0.59

9.
Double the data augmentation for A and C
voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7))
Accuracy: 0.5106068080907745
f1 score : 0.51
```
### Output
```
bagging(n_estimators=11) + knn(n_neighbors=108)
Accuracy: 0.5947212629501727
f1 score : 0.59
```

***

# 3. voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7)) - Accuracy: 0.593
### Input
```
We thought visualization wasn’t the goal, so we modified n_components 0.3 → 0.95

1.
Decision Tree : max_depth = 7
k-fold : 5
Mean accuracy : 0.5858089246930563
F1 score : 0.59

2.
Decision Tree : max_depth = 7
bagging : Decision Tree : n_estimators=10
Accuracy: 0.5688209176122349
F1 score : 0.57

3.
xgboost
params = {
    'objective': 'multi:softmax',
    'num_class': 3,
    'eval_metric': 'logloss',  # set evaluation metrics
    'max_depth': 7,  # maximum depth of the tre
    'eta': 0.1,  # learning rate
    'gamma': 0.1  # Minimum loss reduction value for tree node segmentation
}
Accuracy : 0.588307844104588
f1-score : 0.59

4.
xgboost
params = {
    'objective': 'multi:softmax',
    'num_class': 3,
    'eval_metric': 'logloss',  #set evaluation metrics
    'max_depth': 15,  # maximum depth of the tree
    'eta': 0.005,  # learning rate
    'gamma': 0.1  # Minimum loss reduction value for tree node segmentation
}
Accuracy: 0.576221016280217
0.58

5.
bagging(n_estimators=11) + knn(n_neighbors=101)
Accuracy: 0.5917612234829798
f1 score : 0.59

6.
bagging(n_estimators=11) + knn(n_neighbors=110)
Accuracy: 0.594
f1 score : 0.59

7.
bagging(n_estimators=11) + knn(n_neighbors=108)
Accuracy: 0.5947212629501727
f1 score : 0.59

8.
voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7))
Accuracy: 0.5932412432165762
f1 score : 0.59

9.
Double the data augmentation for A and C
voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7))
Accuracy: 0.5106068080907745
f1 score : 0.51
```
### Output
```
voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7))
Accuracy: 0.5932412432165762
f1 score : 0.59
```

***

# 4. Ordinal Encoding + Log Scaling - Accuracy: 0.589
### Input
```ruby
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
from decimal import *
from sklearn.preprocessing import Normalizer
import seaborn as sns

mms = MinMaxScaler()
rs = RobustScaler()
norm = Normalizer()
scaled_mm = mms.fit_transform(X)
scaled_rbs = rs.fit_transform(X)
X = StandardScaler().fit_transform(X)
X_norm = norm.fit_transform(X)

dfLog = df.copy()
dfLog = pd.concat([dfLog.iloc[:,:5], dfLog.iloc[:,10]], axis=1)
for i in dfLog:
    dfLog[i] = np.log(dfLog[i] + 1)

X_c = pd.DataFrame(X, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])
scaled_mm_c = pd.DataFrame(scaled_mm, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])
scaled_rbs_c = pd.DataFrame(scaled_rbs, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])
scaled_norm_c = pd.DataFrame(X_norm, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])

fig, (ax1, ax2, ax3) = plt.subplots(ncols=3, figsize=(6,5))
ax1.set_title('After Min-MaxScaling')
sns.kdeplot(scaled_mm_c, ax=ax1)
ax2.set_title('After Robust Scaling')
sns.kdeplot(scaled_rbs_c, ax=ax2)
ax3.set_title('After Standard Scaling')
sns.kdeplot(X_c, ax=ax3)
plt.show()

fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(6,5))
ax1.set_title('After Log Scaling')
sns.kdeplot(dfLog, ax=ax1)
ax2.set_title('After Vector Normalization')
sns.kdeplot(scaled_norm_c, ax=ax2)
plt.show()

#Encode column where their datatype is string
from sklearn.preprocessing import OrdinalEncoder

#Gender
oe = OrdinalEncoder()
oe.fit(df['Gender'].values.reshape(-1,1))
df['Gender'] = oe.fit_transform(df['Gender'].values.reshape(-1,1))
print(df['Gender'])

#EthnicGroup
oe = OrdinalEncoder()
oe.fit(df['EthnicGroup'].values.reshape(-1,1))
df['EthnicGroup'] = oe.fit_transform(df['EthnicGroup'].values.reshape(-1,1))

#ParentEduc
ParentEduc_mapping = {'some high school':0,'high school':1,'some college':2,"associate's degree":3,"bachelor's degree":4,"master's degree":5}
df['ParentEduc'] = df['ParentEduc'].map(ParentEduc_mapping)

#LunchType
oe = OrdinalEncoder()
oe.fit(df['LunchType'].values.reshape(-1,1))
df['LunchType'] = oe.fit_transform(df['LunchType'].values.reshape(-1,1))

#TestPrep
oe = OrdinalEncoder()
oe.fit(df['TestPrep'].values.reshape(-1,1))
df['TestPrep'] = oe.fit_transform(df['TestPrep'].values.reshape(-1,1))

#ParentMaritalStatus
oe = OrdinalEncoder()
oe.fit(df['ParentMaritalStatus'].values.reshape(-1,1))
df['ParentMaritalStatus'] = oe.fit_transform(df['ParentMaritalStatus'].values.reshape(-1,1))

#PracticeSport
PracticeSport_mapping = {'never':0,'sometimes':1,'regularly':2}
df['PracticeSport'] = df['PracticeSport'].map(PracticeSport_mapping)

#IsFirstChild
oe = OrdinalEncoder()
oe.fit(df['IsFirstChild'].values.reshape(-1,1))
df['IsFirstChild'] = oe.fit_transform(df['IsFirstChild'].values.reshape(-1,1))

#TransportMeans
oe = OrdinalEncoder()
oe.fit(df['TransportMeans'].values.reshape(-1,1))
df['TransportMeans'] = oe.fit_transform(df['TransportMeans'].values.reshape(-1,1))

#WklyStudyHours
WklyStudyHours_mapping = {'< 5':0,'5 - 10':1,'> 10':2}
df['WklyStudyHours'] = df['WklyStudyHours'].map(WklyStudyHours_mapping)

```
### Output
```
Evaluation Metrics
Accuracy scores: [0.58904785 0.59782877 0.58721934 0.59363434 0.582038]
Mean accuracy: 0.5899536615912179
```

***

# 5. Min-Max Scaling + Ordinal Encoding + Leave One Out Evaluation - Accuracy: 0.588 
### Input
```ruby
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
import seaborn as sns

mms = MinMaxScaler()
rs = RobustScaler()
scaled_mm = mms.fit_transform(X)
scaled_rbs = rs.fit_transform(X)
X = StandardScaler().fit_transform(X)

X_c = pd.DataFrame(X, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])
scaled_mm_c = pd.DataFrame(scaled_mm, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])
scaled_rbs_c = pd.DataFrame(scaled_rbs, columns=['Gender', 'EthnicGroup', 'ParentEduc', 'LunchType', 'TestPrep', 'WklyStudyHours'])

fig, (ax1, ax2, ax3) = plt.subplots(ncols=3, figsize=(6,5))
ax1.set_title('After Min-MaxScaling')
sns.kdeplot(scaled_mm_c, ax=ax1)
ax2.set_title('After Robust Scaling')
sns.kdeplot(scaled_rbs_c, ax=ax2)
ax3.set_title('After Standard Scaling')
sns.kdeplot(X_c, ax=ax3)
plt.show()

_#(*) 참조: http://benalexkeen.com/feature-scaling-with-scikit-learn/_ 

#Encode column where their datatype is string
from sklearn.preprocessing import OrdinalEncoder

#Gender
oe = OrdinalEncoder()
oe.fit(df['Gender'].values.reshape(-1,1))
df['Gender'] = oe.fit_transform(df['Gender'].values.reshape(-1,1))
print(df['Gender'])

#EthnicGroup
oe = OrdinalEncoder()
oe.fit(df['EthnicGroup'].values.reshape(-1,1))
df['EthnicGroup'] = oe.fit_transform(df['EthnicGroup'].values.reshape(-1,1))

#ParentEduc
ParentEduc_mapping = {'some high school':0,'high school':1,'some college':2,"associate's degree":3,"bachelor's degree":4,"master's degree":5}
df['ParentEduc'] = df['ParentEduc'].map(ParentEduc_mapping)

#LunchType
oe = OrdinalEncoder()
oe.fit(df['LunchType'].values.reshape(-1,1))
df['LunchType'] = oe.fit_transform(df['LunchType'].values.reshape(-1,1))

#TestPrep
oe = OrdinalEncoder()
oe.fit(df['TestPrep'].values.reshape(-1,1))
df['TestPrep'] = oe.fit_transform(df['TestPrep'].values.reshape(-1,1))

#ParentMaritalStatus
oe = OrdinalEncoder()
oe.fit(df['ParentMaritalStatus'].values.reshape(-1,1))
df['ParentMaritalStatus'] = oe.fit_transform(df['ParentMaritalStatus'].values.reshape(-1,1))

#PracticeSport
PracticeSport_mapping = {'never':0,'sometimes':1,'regularly':2}
df['PracticeSport'] = df['PracticeSport'].map(PracticeSport_mapping)

#IsFirstChild
oe = OrdinalEncoder()
oe.fit(df['IsFirstChild'].values.reshape(-1,1))
df['IsFirstChild'] = oe.fit_transform(df['IsFirstChild'].values.reshape(-1,1))

#TransportMeans
oe = OrdinalEncoder()
oe.fit(df['TransportMeans'].values.reshape(-1,1))
df['TransportMeans'] = oe.fit_transform(df['TransportMeans'].values.reshape(-1,1))

#WklyStudyHours
WklyStudyHours_mapping = {'< 5':0,'5 - 10':1,'> 10':2}
df['WklyStudyHours'] = df['WklyStudyHours'].map(WklyStudyHours_mapping)

#Leave one out method
from sklearn.model_selection import LeaveOneOut

loo = LeaveOneOut()
accuracy_scores = cross_val_score(knn, pcaX, y_grade, cv=100)
print("Leave One Out Method")
print("Accuracy scores:", accuracy_scores)
print("Mean accuracy:", np.mean(accuracy_scores))
```
### Output
```
Mean accuracy: 0.5882741550017071
```