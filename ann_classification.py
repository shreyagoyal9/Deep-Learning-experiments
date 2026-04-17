# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Dataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Build ANN model
model = Sequential()

model.add(Dense(units=10, activation='relu', input_dim=4))
model.add(Dense(units=3, activation='softmax'))

# Compile model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train, epochs=50, batch_size=5)

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test)

print("\nAccuracy:", accuracy)

# 🔥 Predict classes
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

print("\nPredicted Classes:", predicted_classes)
print("Actual Classes:   ", y_test)

# 🔥 Convert numbers to class names (THIS IS YOUR DOUBT PART)
class_names = data.target_names

print("\nDetailed Classification Output:\n")
for i in range(len(predicted_classes)):
    print("Predicted:", class_names[predicted_classes[i]],
          "| Actual:", class_names[y_test[i]])

# Plot graph
plt.plot(history.history['accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.show()