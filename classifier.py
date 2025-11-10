from PIL import Image
import numpy as np
import os, os.path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
import scipy.ndimage as ndimage


def formatImage(imgPath):
    img = Image.open(imgPath).convert("RGBA")
    data = np.array(img)

    # Split channels
    r, g, b, a = data.T

    # Create mask: any pixel with alpha > 0 → black, else white
    mask = a > 0
    data[..., :-1][mask.T] = (0, 0, 0)  # RGB to black
    data[..., :-1][~mask.T] = (255, 255, 255)  # background to white

    # Convert back to grayscale
    result = Image.fromarray(data[..., :-1]).convert("L")

    # Save the output images
    save_path = imgPath.replace("dataset", "output", 1)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    result.save(save_path)

    return result


def loadDataset(basepath="./dataset"):
    processedDataPath = "processedData.npz"
    if os.path.exists(processedDataPath):
        print("Found pre-processed data")
        data = np.load(processedDataPath)
        return data["X"], data["Y"]

    images = []
    labels = []

    for digit in range(10):
        folderPath = os.path.join(basepath, str(digit))
        print(f"Loading images from {folderPath}")

        for filename in os.listdir(folderPath):
            if filename.endswith(".png"):
                imagePath = os.path.join(folderPath, filename)
                img = formatImage(imagePath)

                img_array = np.array(img)  # 28x28 array, 0=black, 255=white

                # Original version
                images.append(img_array.flatten())
                labels.append(digit)

                # Thinned version (single-stroke-like)
                binary = img_array == 0  # Black pixels
                eroded = ndimage.binary_erosion(
                    binary, structure=np.ones((3, 3)), iterations=1
                )
                img_thinned = np.where(eroded, 0, 255)
                images.append(img_thinned.flatten())
                labels.append(digit)

    X = np.array(images)
    Y = np.array(labels)

    print("Saving processed data")
    np.savez_compressed(processedDataPath, X=X, Y=Y)

    return X, Y


def createKNNModel(n_neighbors=5, test_size=0.25, random_state=69, n_components=300):
    x_data, y_labels = loadDataset()

    print("\n--- Data Loading Complete ---")
    print("Shape of the images array (x_data):", x_data.shape)
    print("Shape of the labels array (y_labels):", y_labels.shape)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(x_data)

    # 2. Apply PCA on the scaled data
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X_scaled)

    print("\nShape of the original data:", x_data.shape)
    print("Shape of the scaled data:", X_scaled.shape)
    print("Shape of the reduced data:", X_reduced.shape)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X_reduced, y_labels, test_size=test_size, random_state=random_state
    )

    knn = KNeighborsClassifier(n_neighbors=n_neighbors)

    knn.fit(X_train, Y_train)

    # Make predictions on the testing data
    y_pred = knn.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(Y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")

    # Generate a confusion matrix
    cm = confusion_matrix(Y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    # Generate a detailed classification report
    # This includes precision, recall, and F1-score
    report = classification_report(Y_test, y_pred)
    print("\nClassification Report:")
    print(report)

    return knn, scaler, pca
