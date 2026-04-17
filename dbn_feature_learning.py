# Import libraries
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score

# Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Normalize data
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# RBM (acts like DBN layer)
rbm = BernoulliRBM(n_components=64, learning_rate=0.01, n_iter=10, random_state=0)

# Logistic Regression (classifier)
logistic = LogisticRegression(max_iter=1000)

# Pipeline = RBM + Logistic
dbn = Pipeline(steps=[('rbm', rbm), ('logistic', logistic)])

# Train model
dbn.fit(X_train, y_train)

# Predict
y_pred = dbn.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Show some predictions
plt.figure(figsize=(8, 4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(X_test[i].reshape(8, 8), cmap='gray')
    plt.title(f"Pred: {y_pred[i]}")
    plt.axis('off')

plt.suptitle("DBN Predictions")
plt.show()