from flask import Flask, request
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

app = Flask(__name__)
model = load_model("brain_tumor_model.h5")
classes = sorted(os.listdir("data/Training"))

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        file = request.files["file"]
        img = Image.open(file).resize((128,128))
        img = np.array(img) / 255.0
        img = img.reshape(1,128,128,3)

        prediction = classes[np.argmax(model.predict(img))]
        return f"<h2>Prediction: {prediction}</h2>"

    return '''
    <h2>Brain Tumor Detection Using CNN</h2>
    <form method="post" enctype="multipart/form-data">
        <input type="file" name="file">
        <input type="submit">
    </form>
    '''

app.run(debug=True)
