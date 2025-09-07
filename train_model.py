import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Load preprocessed dataset (landmarks + labels) from text file
data_file = "data.txt"
data = np.loadtxt(data_file)

# Separate features (X) and labels (y)
X = data[:, :-1]  # All columns except last → features (landmark points)
y = data[:, -1]   # Last column → labels (emotion indices)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,        # 20% of data used for testing
    random_state=42,      # reproducibility
    shuffle=True,         # shuffle before splitting
    stratify=y            # preserve class distribution
)

# Initialize Random Forest classifier
rf_classifier = RandomForestClassifier()

# Train classifier on training data
rf_classifier.fit(X_train, y_train)

# Predict labels for test dataset
y_pred = rf_classifier.predict(X_test)

# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")  # print accuracy in percentage
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save trained model to pickle file
with open('./model.p', 'wb') as f:
    pickle.dump(rf_classifier, f)
