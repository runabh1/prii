# Ant vs Bee Image Classifier

This desktop application allows users to upload an image and classify it as either an "Ant" or a "Bee" using a pre-trained TensorFlow/Keras model.

---

## Line-by-Line Code Explanation

### 1. Imports
- **`import tkinter as tk`**: The main library for creating the desktop window (GUI).
- **`from tkinter import filedialog, messagebox`**: Tools for the "Open File" dialog and pop-up error/warning messages.
- **`from PIL import Image, ImageTk`**: The Pillow library, used to open, resize, and display various image formats (JPG, PNG, etc.) in Tkinter.
- **`import numpy as np`**: Used for mathematical operations on image data (converting images to arrays and normalizing pixels).
- **`import tensorflow as tf`**: The core library that loads the AI model and performs the prediction.
- **`import os`**: Used for file system operations, like checking if the model file exists or renaming files.
- **`import h5py`, `import json`**: Used to patch the `.h5` model file if it has compatibility issues with newer Keras versions.

### 2. The Application Class (`AntBeeClassifierApp`)
#### `__init__(self, root)`:
- Initializes the main window settings (Title: "Ant vs Bee Image Classifier", Size: 600x700).
- Sets the background color to a light gray (`#f0f0f0`).
- Triggers `self.load_model()` and `self.setup_ui()` immediately.

#### `load_model(self)`:
- Checks if `ants_bees_classifier.h5` exists.
- Runs `patch_model_if_needed` (a fix for Keras 3 metadata errors).
- Loads the model into memory using `tf.keras.models.load_model`.
- **`compile=False`**: We load the model without compiling to skip optimizer settings that aren't needed for prediction.

#### `patch_model_if_needed(self, file_path)`:
- This is a specialized function I added to fix a common error: `Unrecognized keyword arguments passed to Dense: {'quantization_config': None}`.
- It opens the `.h5` file using `h5py`, searches for the `model_config` string, and removes the incompatible `quantization_config` keys.

#### `setup_ui(self)`:
- **`tk.Label` (Header)**: Displays the big title text at the top.
- **`tk.Canvas`**: A 400x400 white box where the uploaded image will be shown.
- **`tk.Button` (Upload)**: Triggers the `upload_image` function. Styled in green.
- **`tk.Button` (Predict)**: Triggers the `predict_image` function. Styled in blue.
- **`tk.Label` (Result)**: An empty label that updates to "Prediction: Bee" or "Prediction: Ant" after the AI runs.

#### `upload_image(self)`:
- Opens a Windows file explorer to select an image.
- Uses `Image.open(...).convert('RGB')` to ensure the image has exactly 3 color channels (Red, Green, Blue), filtering out transparency layers that could break the model.
- Resizes a thumbnail of the image to fit inside the 400x400 canvas.

#### `predict_image(self)`:
- **Error Handling**: Checks if a model is loaded and if an image has been selected before starting.
- **Preprocessing**:
    - **`resize((150, 150))`**: The model expects exactly 150x150 pixels.
    - **`np.array(...).astype(np.float32)`**: Converts pixels into numbers.
    - **`/ 255.0`**: Normalizes values from 0-255 (standard color) to 0.0-1.0 (what AI prefers).
    - **`np.expand_dims(..., axis=0)`**: Turns a single image into a "batch of 1" so the model can process it.
- **Prediction Logic**:
    - Runs `self.model.predict(img_array)`.
    - Retrieves a value between 0 and 1.
    - **Thresholding**: If the value is > 0.5, it’s a Bee. Otherwise, it’s an Ant.
    - Updates the UI text and colors (Gold for Bee, Brown for Ant).

### 3. Main Execution Block
- **Renaming Logic**: If the file is named `ants_bees_classifier (1).h5` (common after downloading), it automatically renames it to `ants_bees_classifier.h5` to match the code's configuration.
- **`root.mainloop()`**: Starts the application loop, keeping the window open and responsive to clicks.

---

## Technical Requirements
- Python 3.x
- `tensorflow`
- `numpy`
- `pillow`
- `h5py` (for the model patch)
