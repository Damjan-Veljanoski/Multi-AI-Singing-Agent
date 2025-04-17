from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Step 1: Load Extracted Features
df = pd.read_csv("dxv272/vocal_features.csv")

df = df[df['Genre'].isin(["blues", "hiphop", "reggae", "pop"])]

df.iloc[:, 1:] = df.iloc[:, 1:].fillna(df.iloc[:, 1:].mean())

#defined like that so it can be found the best combination of features if that is needed
used_features = [
    "MFCC0", "MFCC1", "MFCC2", "MFCC3", "MFCC4", "MFCC5", "MFCC6", "MFCC7", "MFCC8", "MFCC9", "MFCC10", "MFCC11", "MFCC12",
    "SpectralContrast0", "SpectralContrast1", "SpectralContrast2", "SpectralContrast3", "SpectralContrast4", "SpectralContrast5", "SpectralContrast6",
    "ZCR", "Pitch"]

# S
X = df[used_features].values
y = df['Genre'].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\n\U0001F3AF Class distribution before training:")
class_counts = pd.Series(y).value_counts()
print(class_counts)

#applying class weight mannualy to achive best possible accuracy
custom_class_weights = {0: 1.1, 1: 0.7, 2: 1.1, 3:0.7}
svm_model = SVC(kernel='rbf', C=4, gamma=0.02
                , probability=True, class_weight=custom_class_weights)

# normalizing the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# classig train test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=43, stratify=y_encoded)
print(f" Training set: {X_train.shape}, Test set: {X_test.shape}")
dropout_mask = np.random.binomial(1, 0.9, X_train.shape)
X_train_dropout = X_train * dropout_mask

# Train the model using the masked training data
svm_model.fit(X_train_dropout, y_train)

svm_model.fit(X_train, y_train)

y_train_pred = svm_model.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f" Training Accuracy: {train_accuracy:.4f}")
#  Evaluation of the model
y_pred = svm_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Final Test Accuracy: {accuracy:.4f}")

# Classification Report
print("\n ClassificationReport:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Drawing of the Confusion Matrix to see relation between classes
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix: Genre Classification")
plt.show()

# Plotting of recalls and F1 scores for visualization
report = classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True)
genres = list(report.keys())[:-3]
f1_scores = [report[g]['f1-score'] for g in genres]
recall_scores = [report[g]['recall'] for g in genres]

x = np.arange(len(genres))
width = 0.4
plt.figure(figsize=(10, 6))
plt.bar(x - width/2, f1_scores, width=width, label="F1-Score", color='blue')
plt.bar(x + width/2, recall_scores, width=width, label="Recall", color='orange')
plt.xticks(ticks=x, labels=genres, rotation=45)
plt.ylabel("Score")
plt.title("F1-Score & Recall per Genre")
plt.legend()
plt.show()

# Saving the label encoders, scalers and the model
joblib.dump(svm_model, "model/svm_genre_classifier.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(label_encoder, "model/label_encoder.pkl")
