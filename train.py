from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from model import build_model

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# Load training data
train_gen = ImageDataGenerator(rescale=1./255)
train_data = train_gen.flow_from_directory(
    "data/Training",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# Load testing data
test_gen = ImageDataGenerator(rescale=1./255)
test_data = test_gen.flow_from_directory(
    "data/Testing",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# Build model
model = build_model(train_data.num_classes)

model.compile(
    optimizer=Adam(0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS
)

# Save model
model.save("brain_tumor_model.h5")
print("✅ Model training completed and saved")
