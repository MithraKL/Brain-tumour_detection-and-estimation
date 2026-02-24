import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# -----------------------------
# 1. Generate Synthetic MRI Data
# -----------------------------

def generate_synthetic_data(num_samples=500, img_size=64):
    X = []
    y = []

    for _ in range(num_samples):
        # Base brain image (random noise)
        image = np.random.normal(loc=0.5, scale=0.2, size=(img_size, img_size))

        # Randomly decide tumor or not
        label = np.random.choice([0, 1])

        if label == 1:
            # Add circular bright spot as tumor
            x_center = np.random.randint(20, 44)
            y_center = np.random.randint(20, 44)
            radius = np.random.randint(5, 10)

            for x in range(img_size):
                for y_coord in range(img_size):
                    if (x - x_center)**2 + (y_coord - y_center)**2 < radius**2:
                        image[x, y_coord] = 1.0  # tumor area brighter

        X.append(image)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Normalize & reshape
    X = X.reshape(-1, img_size, img_size, 1)

    return X, y


# Generate data
X, y = generate_synthetic_data()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 2. Build CNN Model
# -----------------------------

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 3. Train Model
# -----------------------------

history = model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# -----------------------------
# 4. Evaluate Model
# -----------------------------

loss, accuracy = model.evaluate(X_test, y_test)
print("\nTest Accuracy:", accuracy)

# -----------------------------
# 5. Test Prediction
# -----------------------------

sample = X_test[0].reshape(1, 64, 64, 1)
prediction = model.predict(sample)

if prediction[0][0] > 0.5:
    print("\n🧠 Tumor Detected")
else:
    print("\n✅ No Tumor Detected")

# Show sample image
plt.imshow(X_test[0].reshape(64,64), cmap='gray')
plt.title("Sample MRI")
plt.show()