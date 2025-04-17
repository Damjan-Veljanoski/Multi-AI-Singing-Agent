from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
#same dataset
df = pd.read_csv("vocal_features.csv")
df = df[df['Genre'].isin(["blues", "hiphop", "reggae", "pop"])]
df.iloc[:, 1:] = df.iloc[:, 1:].fillna(df.iloc[:, 1:].mean())
#using the same final features as in the svm model for real comparison.
used_features = [
    "MFCC0", "MFCC1", "MFCC2", "MFCC3", "MFCC4", "MFCC5", "MFCC6", "MFCC7", "MFCC8", "MFCC9", "MFCC10", "MFCC11", "MFCC12",
    "SpectralContrast0", "SpectralContrast1", "SpectralContrast2", "SpectralContrast3", "SpectralContrast4", "SpectralContrast5", "SpectralContrast6",
    "ZCR", "Pitch"]

X = df[used_features].values
y = df['Genre'].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nClass distribution:")
class_counts = pd.Series(y).value_counts()
print(class_counts)

# computing classweight automatically for faster testing
class_weights_array = compute_class_weight(class_weight='balanced', classes=np.unique(y_encoded), y=y_encoded)
class_weights = {i: weight for i, weight in enumerate(class_weights_array)}

#normalizing the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test splt sasme as the on with SVM
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# using grid search for faster testing.
#parameters tunned: n_estimators,max_depth, min_samples_split,min_samples_leaf
param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_model = RandomForestClassifier(random_state=42, class_weight=class_weights)
#applying the grid search
grid_search = GridSearchCV(estimator=rf_model, param_grid=param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

best_rf_model = grid_search.best_estimator_

# evaluation same as the SVm
y_pred = best_rf_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Final Test Accuracy: {accuracy:.4f}")

print("\n ClassificationReport:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# plotting conf matrix to compare missclassification to SVM
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix: Genre Classification Random Forest")
plt.show()

report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
genres = list(report.keys())[:-3]
f1_scores = [report[g]['f1-score'] for g in genres]
recall_scores = [report[g]['recall'] for g in genres]
#ploting the F1 and Recall to compare accuracy with the SVM
x = np.arange(len(genres))
width = 0.4
plt.figure(figsize=(10, 6))
plt.bar(x - width/2, f1_scores, width=width, label="F1-Score", color='blue')
plt.bar(x + width/2, recall_scores, width=width, label="Recall", color='orange')
plt.xticks(ticks=x, labels=genres, rotation=45)
plt.ylabel("Score")
plt.title("F1-Score & Recall per Genre Random Forest")
plt.legend()
plt.show()


