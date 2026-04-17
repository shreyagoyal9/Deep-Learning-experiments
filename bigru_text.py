# Import libraries
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Sample text data
texts = [
    "I love deep learning",
    "Deep learning is powerful",
    "I enjoy learning new things",
    "Machine learning is interesting"
]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

# Prepare input-output pairs
X = []
y = []

for seq in sequences:
    for i in range(1, len(seq)):
        X.append(seq[:i])
        y.append(seq[i])

# Padding
max_len = max(len(seq) for seq in X)
X = pad_sequences(X, maxlen=max_len)

y = np.array(y)

# Vocabulary size
vocab_size = len(tokenizer.word_index) + 1

# Build BiGRU model
model = Sequential()

model.add(Embedding(input_dim=vocab_size, output_dim=10, input_length=max_len))
model.add(Bidirectional(GRU(32)))
model.add(Dense(vocab_size, activation='softmax'))

# Compile model
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train model
model.fit(X, y, epochs=200, verbose=1)

# Function to predict next word
def predict_next_word(text):
    seq = tokenizer.texts_to_sequences([text])[0]
    seq = pad_sequences([seq], maxlen=max_len)
    pred = model.predict(seq)
    predicted_word = tokenizer.index_word[np.argmax(pred)]
    print("Input:", text)
    print("Predicted next word:", predicted_word)

# Test prediction
predict_next_word("deep learning")
predict_next_word("machine learning")