# 🔷 Import libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import mnist

# 🔷 Load dataset
(x_train, _), (x_test, _) = mnist.load_data()

# Normalize
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

# Flatten
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# 🔷 Latent dimension
latent_dim = 2

# 🔷 Encoder
inputs = layers.Input(shape=(784,))
h = layers.Dense(128, activation='relu')(inputs)

z_mean = layers.Dense(latent_dim)(h)
z_log_var = layers.Dense(latent_dim)(h)

# ✅ FIXED Sampling (use tensorflow, not numpy)
def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=(tf.shape(z_mean)[0], latent_dim))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# ✅ FIXED Lambda with output shape
z = layers.Lambda(sampling, output_shape=(latent_dim,))([z_mean, z_log_var])

# 🔷 Decoder
decoder_h = layers.Dense(128, activation='relu')
decoder_out = layers.Dense(784, activation='sigmoid')

h_decoded = decoder_h(z)
outputs = decoder_out(h_decoded)

# 🔷 Model
vae = Model(inputs, outputs)

# 🔷 Compile
vae.compile(optimizer='adam', loss='mse')

# 🔷 Train
vae.fit(x_train, x_train,
        epochs=20,
        batch_size=128,
        validation_data=(x_test, x_test))

# 🔷 Generate new images
z_sample = tf.random.normal(shape=(10, latent_dim))
generated = vae.layers[-1](vae.layers[-2](z_sample))

# 🔷 Show images
plt.figure(figsize=(10, 2))
for i in range(10):
    ax = plt.subplot(1, 10, i + 1)
    plt.imshow(generated[i].numpy().reshape(28, 28), cmap='gray')
    plt.axis('off')

plt.suptitle("Generated Images (VAE)")
plt.show()