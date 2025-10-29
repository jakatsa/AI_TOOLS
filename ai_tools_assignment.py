# ai_tools_assignment.py
# ======================
# AI Tools Assignment
# Author: [Your Name]
# ---------------------------------------------

import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models
import spacy

# ------------------------------------------------------------
# PART 1: Classical ML - Decision Tree on Iris Dataset
# ------------------------------------------------------------

print("\n🌸 Running Decision Tree on Iris dataset...")

iris = datasets.load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nDecision Tree Classification Report:")
print(classification_report(y_test, y_pred))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# ------------------------------------------------------------
# PART 2: Deep Learning - CNN on MNIST Dataset
# ------------------------------------------------------------

print("\n🧠 Training CNN on MNIST dataset...")

mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize data
X_train, X_test = X_train / 255.0, X_test / 255.0
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=3, validation_split=0.1, verbose=1)

test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n✅ CNN Test Accuracy: {test_acc * 100:.2f}%")

# Plot training curve
plt.plot(history.history['accuracy'], label='Train acc')
plt.plot(history.history['val_accuracy'], label='Val acc')
plt.title('CNN Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# ------------------------------------------------------------
# PART 3: NLP - spaCy Named Entity Recognition & Sentiment
# ------------------------------------------------------------

print("\n💬 Running NLP demo with spaCy...")

nlp = spacy.load("en_core_web_sm")

texts = [
    "The iPhone 15 is amazing, but it's too expensive.",
    "Google's new AI model is quite impressive.",
    "I love the design of the new Tesla car!"
]

for text in texts:
    doc = nlp(text)
    print(f"\nText: {text}")
    print("Entities:")
    for ent in doc.ents:
        print(f" - {ent.text} ({ent.label_})")

    # Simple sentiment rule
    if any(word in text.lower() for word in ["love", "amazing", "impressive"]):
        sentiment = "Positive 😊"
    elif "expensive" in text.lower():
        sentiment = "Mixed 😐"
    else:
        sentiment = "Neutral 😶"
    print("Sentiment:", sentiment)

# ------------------------------------------------------------
# PART 4: Ethics & Optimization Notes
# ------------------------------------------------------------

print("\n⚖️ Ethics & Optimization Notes:")
print("""
- Ensure datasets are diverse and unbiased to avoid discrimination.
- Models should be transparent and explainable.
- Optimize responsibly: avoid overfitting and consider computational cost.
""")

print("\n✅ Assignment Complete!")
