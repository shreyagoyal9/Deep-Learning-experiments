# Import libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.datasets import mnist

# Load dataset
(x_train, _), (_, _) = mnist.load_data()

# Normalize to [-1, 1]
x_train = (x_train.astype("float32") - 127.5) / 127.5
x_train = np.expand_dims(x_train, axis=-1)

BUFFER_SIZE = 60000
BATCH_SIZE = 128
noise_dim = 100
EPOCHS = 50

dataset = tf.data.Dataset.from_tensor_slices(x_train)\
    .shuffle(BUFFER_SIZE)\
    .batch(BATCH_SIZE)

# Generator model
def build_generator():
    model = tf.keras.Sequential()
    model.add(layers.Dense(256, activation='relu', input_dim=noise_dim))
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dense(1024, activation='relu'))
    model.add(layers.Dense(28 * 28 * 1, activation='tanh'))
    model.add(layers.Reshape((28, 28, 1)))
    return model

# Discriminator model
def build_discriminator():
    model = tf.keras.Sequential()
    model.add(layers.Flatten(input_shape=(28, 28, 1)))
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.Dense(1, activation='sigmoid'))
    return model

# Build models
generator = build_generator()
discriminator = build_discriminator()

# Compile discriminator
discriminator.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Build GAN (generator + frozen discriminator)
discriminator.trainable = False

gan_input = tf.keras.Input(shape=(noise_dim,))
generated_image = generator(gan_input)
gan_output = discriminator(generated_image)

gan = tf.keras.Model(gan_input, gan_output)
gan.compile(optimizer='adam', loss='binary_crossentropy')

# Training loop
for epoch in range(EPOCHS):
    for batch in dataset:

        batch_size = batch.shape[0]

        # Train discriminator
        noise = np.random.normal(0, 1, (batch_size, noise_dim))
        fake_images = generator.predict(noise, verbose=0)

        real_labels = np.ones((batch_size, 1))
        fake_labels = np.zeros((batch_size, 1))

        discriminator.trainable = True

        d_loss_real = discriminator.train_on_batch(batch, real_labels)
        d_loss_fake = discriminator.train_on_batch(fake_images, fake_labels)

        # Train generator
        noise = np.random.normal(0, 1, (batch_size, noise_dim))
        misleading_labels = np.ones((batch_size, 1))

        discriminator.trainable = False

        g_loss = gan.train_on_batch(noise, misleading_labels)

    print("Epoch {}/{} completed".format(epoch + 1, EPOCHS))

# Generate images
noise = np.random.normal(0, 1, (10, noise_dim))
generated_images = generator.predict(noise)

# Display images
plt.figure(figsize=(10, 2))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(generated_images[i, :, :, 0], cmap='gray')
    plt.axis('off')

plt.suptitle("Generated Images (GAN)")
plt.show()