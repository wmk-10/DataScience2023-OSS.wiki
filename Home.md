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
# 3. voting(bagging(n_estimators=11) + knn(n_neighbors=108) + bagging(n_estimators=11) + knn(max_depth=7)) - Accuracy: 0.593
# 4. Ordinal Encoding + Log Scaling - Accuracy: 0.589
# 5. Min-Max Scaling + Ordinal Encoding + Leave One Out Evaluation - Accuracy: 0.588 