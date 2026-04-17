# 🔷 Import libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.datasets import mnist

# 🔷 Load dataset (MNIST digits)
(x_train, _), (x_test, _) = mnist.load_data()

# 🔷 Normalize data (0 to 1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 🔷 Flatten images (28x28 → 784)
x_train = x_train.reshape((len(x_train), 784))
x_test = x_test.reshape((len(x_test), 784))

# 🔷 Define dimensions
input_dim = 784
encoding_dim = 32   # compressed size

# 🔷 Input layer
input_layer = Input(shape=(input_dim,))

# 🔷 Encoder (compression)
encoded = Dense(128, activation='relu')(input_layer)
encoded = Dense(encoding_dim, activation='relu')(encoded)

# 🔷 Decoder (reconstruction)
decoded = Dense(128, activation='relu')(encoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

# 🔷 Create Autoencoder model
autoencoder = Model(input_layer, decoded)

# 🔷 Compile model
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

# 🔷 Train model
history = autoencoder.fit(
    x_train, x_train,
    epochs=20,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# 🔷 Print final loss (for record)
print("\nFinal Training Loss:", history.history['loss'][-1])

# 🔷 Evaluate model
loss = autoencoder.evaluate(x_test, x_test)
print("Test Loss:", loss)

# 🔷 Predict (reconstruct images)
decoded_imgs = autoencoder.predict(x_test)

# 🔷 Display Original vs Reconstructed Images
n = 5
plt.figure(figsize=(10, 4))

for i in range(n):
    # 🔹 Original Image
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    plt.axis('off')

    # 🔹 Reconstructed Image
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')

plt.suptitle("Autoencoder: Original vs Reconstructed", fontsize=14)
plt.show()