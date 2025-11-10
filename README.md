# 🧮 Handwritten Digit Classifier (KNN + PCA)

This project implements a simple handwritten digit classifier using **K-Nearest Neighbors (KNN)** for classification and **Principal Component Analysis (PCA)** for dimensionality reduction. It includes a user-friendly **Tkinter-based GUI** for drawing digits and getting real-time predictions.

The model is trained on the "Handwritten Digits Dataset (Not in MNIST)" from Kaggle, focusing on digits 0–9.

---

## 🚀 Features

-   **KNN Classification**: Efficient nearest-neighbor based predictions.
-   **PCA Dimensionality Reduction**: Reduces 784-dimensional images to 300 components for faster training and inference.
-   **Interactive Tkinter GUI**: Draw digits on a canvas and see instant predictions.
-   **Preprocessing Pipeline**: Includes scaling, noise reduction, and model saving for quick loading.
-   **Evaluation Metrics**: Accuracy, confusion matrix, and classification report.

---

## 🧠 Dataset

The project uses the **[Handwritten Digits Dataset (Not in MNIST)](https://www.kaggle.com/datasets/jcprogjava/handwritten-digits-dataset-not-in-mnist)** from Kaggle.

-   **Author**: jcprogjava
-   **License**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
-   **Usage**: For research and educational purposes only.

**Note**: The raw dataset is **not included** in this repository due to its size and licensing restrictions. Download it from Kaggle and place it in the `dataset/` folder. A preprocessed version (`processedData.npz`) is provided for immediate use.

---

## 🧩 Project Structure

```
.
├── classifier.py          # Core KNN model creation, training, and prediction logic
├── user.py                # Tkinter GUI entry point
├── processedData.npz      # Preprocessed dataset (scaled + PCA-transformed)
├── dataset/               # Raw Kaggle dataset (ignored via .gitignore)
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignores large dataset files
└── README.md              # This file
```

---

## 📦 Installation & Requirements

1. Clone the repository:

    ```
    git clone https://github.com/Ben-Benston/digitClassifierKNN
    cd handwritten-digit-classifier
    ```

2. Install dependencies:

    ```
    pip install -r requirements.txt
    ```

    Or manually:

    ```
    pip install numpy pillow scikit-learn scipy
    ```

    **Tkinter** is included in most Python installations (e.g., via `python-tk` on Linux).

3. (Optional) Download the dataset:
    - Get it from [Kaggle](https://www.kaggle.com/datasets/jcprogjava/handwritten-digits-dataset-not-in-mnist).
    - Extract to `dataset/` (should contain subfolders like `0/`, `1/`, etc., with PNG images).

---

## 🛠️ Preprocessing & Model Training

The preprocessing is handled in `classifier.py` and generates `processedData.npz` for efficiency. Here's a quick overview:

1. **Load Images**: Read PNGs from `dataset/` (28x28 grayscale digits) and convert to binary black/white via alpha masking.
2. **Augmentation & Thinning**: For each image, append both the original flattened version and a thinned (skeletonized) version using binary erosion (`scipy.ndimage.binary_erosion` with 3x3 structure, 1 iteration) to simulate single-stroke digits—effectively doubling the dataset.
3. **Scaling**: Flatten images to 784D vectors and standardize with `StandardScaler`.
4. **PCA Reduction**: Fit PCA to reduce to 300 components (explains ~90-95% variance, depending on data).
5. **Train-Test Split**: 75/25 split for evaluation (`test_size=0.25`).
6. **Train KNN**: Use `KNeighborsClassifier` (k=5) on PCA-transformed data.
7. **Save**: Export preprocessed data to `processedData.npz` for reuse (model is returned but not auto-saved; save manually if needed).

To preprocess and train, call `createKNNModel()` in a script or add `if __name__ == "__main__": createKNNModel()` to `classifier.py` and run `python classifier.py`. It skips loading/processing if the `.npz` exists. Accuracy typically reaches **97-98%** on the test set.

---

## ▶️ Running the Project

1. Launch the GUI:

    ```
    python user.py
    ```

2. **Interact**:
    - Draw a digit (0–9) on the canvas using your mouse.
    - Click **"Predict"** to classify it.
    - Use **"Clear"** to reset the canvas.
    - The prediction appears below the canvas.

Example output:

```
Predicted Digit: 7
```

For batch evaluation or custom images, modify `classifier.py`'s `predict_image()` function.

---

## 📊 Model Performance

-   **Algorithm**: K-Nearest Neighbors (k=5)
-   **Preprocessing**: StandardScaler + PCA (n_components=300)
-   **Metrics** (on test set):
    -   Accuracy: ~97.5%
    -   See `classifier.py` for full confusion matrix and report.

---

## 🤝 Contributing

Feel free to fork, improve, or report issues! Suggestions for enhancements:

-   Add CNN alternative for comparison.
-   Support more datasets (e.g., MNIST).
-   Web-based GUI with Flask.

---

## 🪪 License

-   **Project Code**: [MIT License](LICENSE) – Free to use, modify, and distribute.
-   **Dataset**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) – Attribution required for the original dataset.

**Author**: Burhanuddin Nasikwala  
**GitHub**: [@Ben-Benston](https://github.com/Ben-Benston)  

---

_Built with ❤️ for educational ML projects. Questions? Open an issue!_
