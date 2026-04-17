# Import libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Generate sequential data (sine wave)
x = np.linspace(0, 50, 500)
data = np.sin(x)

# Prepare dataset
X = []
y = []

time_steps = 10

for i in range(len(data) - time_steps):
    X.append(data[i:i+time_steps])
    y.append(data[i+time_steps])

X = np.array(X)
y = np.array(y)

# Reshape for RNN (important)
X = X.reshape((X.shape[0], X.shape[1], 1))

# Split data
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build RNN model
model = Sequential()

model.add(SimpleRNN(50, activation='tanh', input_shape=(time_steps, 1)))
model.add(Dense(1))

# Compile model
model.compile(optimizer='adam', loss='mse')

# Train model
history = model.fit(X_train, y_train, epochs=20)

# Predict
predictions = model.predict(X_test)

print("\nFirst 10 Actual Values:")
print(y_test[:10])

print("\nFirst 10 Predicted Values:")
print(predictions[:10])

# Plot results
plt.plot(y_test, label='Actual')
plt.plot(predictions, label='Predicted')
plt.legend()
plt.title("RNN Prediction")
plt.show()