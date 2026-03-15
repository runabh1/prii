import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os
import h5py
import json

class AntBeeClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ant vs Bee Image Classifier")
        self.root.geometry("600x700")
        self.root.configure(bg="#f0f0f0")

        # Load Model
        self.model_path = "ants_bees_classifier.h5"
        self.model = None
        self.load_model()

        # UI Elements
        self.setup_ui()

        self.img_path = None
        self.processed_img = None

    def load_model(self):
        try:
            if os.path.exists(self.model_path):
                # Apply fix for Keras 3 compatibility if needed
                self.patch_model_if_needed(self.model_path)
                # Load without compiling to avoid optimizer issues as well
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
            else:
                pass
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")

    def patch_model_if_needed(self, file_path):
        """Fixes 'quantization_config' error in Keras 3 by removing it from the H5 attributes."""
        try:
            with h5py.File(file_path, 'r+') as f:
                if 'model_config' in f.attrs:
                    raw_config = f.attrs['model_config']
                    if isinstance(raw_config, bytes):
                        raw_config = raw_config.decode('utf-8')
                    
                    if 'quantization_config' in raw_config:
                        config = json.loads(raw_config)
                        
                        def remove_key(obj, key_to_remove):
                            if isinstance(obj, dict):
                                if key_to_remove in obj:
                                    del obj[key_to_remove]
                                for v in obj.values():
                                    remove_key(v, key_to_remove)
                            elif isinstance(obj, list):
                                for item in obj:
                                    remove_key(item, key_to_remove)

                        remove_key(config, 'quantization_config')
                        f.attrs['model_config'] = json.dumps(config).encode('utf-8')
                        print(f"Patched {file_path} for Keras 3 compatibility.")
        except Exception as e:
            print(f"Bypassing model patch due to: {e}")

    def setup_ui(self):
        # Header
        header = tk.Label(self.root, text="Ant vs Bee Classifier", font=("Helvetica", 20, "bold"), bg="#f0f0f0", fg="#333")
        header.pack(pady=20)

        # Image Display Area
        self.canvas = tk.Canvas(self.root, width=400, height=400, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.canvas.pack(pady=10)
        self.img_container = self.canvas.create_image(200, 200, anchor=tk.CENTER)

        # Buttons Frame
        btn_frame = tk.Frame(self.root, bg="#f0f0f0")
        btn_frame.pack(pady=20)

        self.upload_btn = tk.Button(btn_frame, text="Upload Image", command=self.upload_image, font=("Helvetica", 12), width=15, bg="#4CAF50", fg="white", activebackground="#45a049")
        self.upload_btn.grid(row=0, column=0, padx=10)

        self.predict_btn = tk.Button(btn_frame, text="Predict", command=self.predict_image, font=("Helvetica", 12), width=15, bg="#2196F3", fg="white", activebackground="#1e88e5")
        self.predict_btn.grid(row=0, column=1, padx=10)

        # Result Label
        self.result_label = tk.Label(self.root, text="Prediction: None", font=("Helvetica", 16, "italic"), bg="#f0f0f0", fg="#555")
        self.result_label.pack(pady=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if file_path:
            self.img_path = file_path
            try:
                # Load and resize for display
                img = Image.open(file_path).convert('RGB')
                img.thumbnail((400, 400)) # Fit in canvas
                self.tk_img = ImageTk.PhotoImage(img)
                self.canvas.itemconfig(self.img_container, image=self.tk_img)
                self.result_label.config(text="Prediction: None", fg="#555")
            except Exception as e:
                messagebox.showerror("Error", f"Could not load image: {e}")

    def predict_image(self):
        if self.model is None:
            messagebox.showwarning("Warning", f"Model file '{self.model_path}' not found or not loaded.")
            return

        if not self.img_path:
            messagebox.showwarning("Warning", "Please upload an image first!")
            return

        try:
            # Load and preprocess
            img = Image.open(self.img_path).convert('RGB')
            img = img.resize((150, 150))
            img_array = np.array(img).astype(np.float32)
            
            # Normalize
            img_array = img_array / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)

            # Prediction
            prediction = self.model.predict(img_array)
            val = float(prediction[0][0])
            print(f"Raw prediction value: {val:.4f}")

            # Prediction logic:
            # - If prediction value > 0.5 -> display "Prediction: Bee"
            # - Otherwise -> display "Prediction: Ant"
            
            if val > 0.5:
                res_text = "Prediction: Bee"
                color = "#FFD700" # Gold for bee
            else:
                res_text = "Prediction: Ant"
                color = "#8B4513" # SaddleBrown for ant

            self.result_label.config(text=res_text, fg=color)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {e}")

if __name__ == "__main__":
    if not os.path.exists("ants_bees_classifier.h5"):
        # Check if the renamed version exists and rename it if necessary to satisfy requirements
        if os.path.exists("ants_bees_classifier (1).h5"):
            os.rename("ants_bees_classifier (1).h5", "ants_bees_classifier.h5")
            
    root = tk.Tk()
    app = AntBeeClassifierApp(root)
    root.mainloop()
