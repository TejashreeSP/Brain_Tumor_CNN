import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("brain_tumor_model.h5")

# Class labels (must match training folders)
classes = ["glioma", "meningioma", "pituitary", "notumor"]

# Image path (CHANGE THIS)
img_path = "sample.jpg"

# Load and preprocess image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Prediction
predictions = model.predict(img_array)
predicted_index = np.argmax(predictions)
predicted_class = classes[predicted_index]
confidence = predictions[0][predicted_index] * 100

# Display image with prediction
plt.imshow(img)
plt.axis("off")
plt.title(f"Prediction: {predicted_class}\nConfidence: {confidence:.2f}%")
plt.show()

# Print output also
print("Predicted Class:", predicted_class)
print("Confidence:", f"{confidence:.2f}%")
