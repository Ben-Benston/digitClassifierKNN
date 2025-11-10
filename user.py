import tkinter as tk
from tkinter import font
from classifier import createKNNModel
import numpy as np

root = tk.Tk()

root.title("Handwritten Digit Classifier using KNN")

GRID_SIZE = 20
IMG_SIZE = 28
CANVAS_WIDTH = GRID_SIZE * IMG_SIZE
CANVAS_HEIGHT = GRID_SIZE * IMG_SIZE
correctGuesses, incorrectGuesses = 0, 0

knnModel, scaler, pca = createKNNModel()


def onRightAction(event):
    try:
        x = event.x // GRID_SIZE
        y = event.y // GRID_SIZE

        if grid_data[y][x] == 0:  # If it is white
            grid_data[y][x] = 1  # Then turn it to black
            canvas.create_rectangle(
                x * GRID_SIZE,
                y * GRID_SIZE,
                (x + 1) * GRID_SIZE,
                (y + 1) * GRID_SIZE,
                fill="black",
            )
    except IndexError:
        pass


def onLeftAction(event):
    try:
        x = event.x // GRID_SIZE
        y = event.y // GRID_SIZE

        if grid_data[y][x] == 1:  # If it is white
            grid_data[y][x] = 0  # Then turn it to black
            canvas.create_rectangle(
                x * GRID_SIZE,
                y * GRID_SIZE,
                (x + 1) * GRID_SIZE,
                (y + 1) * GRID_SIZE,
                fill="white",
            )
    except IndexError:
        pass


def clearCanvas():
    global grid_data
    canvas.delete("all")
    grid_data = [[0 for _ in range(IMG_SIZE)] for _ in range(IMG_SIZE)]
    for i in range(IMG_SIZE):
        canvas.create_line(0, (i + 1) * GRID_SIZE, CANVAS_WIDTH, (i + 1) * GRID_SIZE)
        canvas.create_line(i * GRID_SIZE, 0, i * GRID_SIZE, CANVAS_HEIGHT)


def predict():
    # Invert and scale to match dataset: drawn (1) -> 0, background (0) -> 255
    image_array = (1 - np.array(grid_data)) * 255
    flat_image = image_array.flatten().reshape(1, -1)
    scaled = scaler.transform(flat_image)
    reduced = pca.transform(scaled)
    predicted = knnModel.predict(reduced)[0]
    prediction_text.set(f"Prediction: {predicted}")


def passed():
    global correctGuesses, incorrectGuesses
    correctGuesses += 1
    accuracy.set(f"Accuracy: {(correctGuesses/(correctGuesses+incorrectGuesses))*100}%")


def failed():
    global correctGuesses, incorrectGuesses
    incorrectGuesses += 1
    accuracy.set(f"Accuracy: {(correctGuesses/(correctGuesses+incorrectGuesses))*100}%")


canvas = tk.Canvas(root, width=CANVAS_WIDTH, height=CANVAS_HEIGHT, bg="white")
canvas.pack()

for i in range(IMG_SIZE):
    canvas.create_line(0, (i + 1) * GRID_SIZE, CANVAS_WIDTH, (i + 1) * GRID_SIZE)
    canvas.create_line(i * GRID_SIZE, 0, i * GRID_SIZE, CANVAS_HEIGHT)

# Create a 28x28 grid initialized to all zeros (white)
grid_data = [[0 for _ in range(IMG_SIZE)] for _ in range(IMG_SIZE)]

# Bind the function to the canvas click events
canvas.bind("<Button-1>", onRightAction)
canvas.bind("<B1-Motion>", onRightAction)
canvas.bind("<Button-3>", onLeftAction)
canvas.bind("<B3-Motion>", onLeftAction)

# Create a frame for the buttons
button_frame = tk.Frame(root)
button_frame.pack(pady=10)  # pady adds some vertical padding

customFont = font.Font(family="Helvetica", size=10)

# Create the Predict button
predict_button = tk.Button(
    button_frame, text="Predict", command=predict, font=customFont
)
predict_button.pack(side=tk.LEFT, padx=10)  # side=tk.LEFT places it to the left

# Create the Clear button
clear_button = tk.Button(
    button_frame, text="Clear", command=clearCanvas, font=customFont
)
clear_button.pack(side=tk.LEFT, padx=10)

# Create the Pass button
passBtn = tk.Button(button_frame, text="Pass", command=passed, font=customFont)
passBtn.pack(side=tk.LEFT, padx=10)

# Create the Fail button
failBtn = tk.Button(button_frame, text="Fail", command=failed, font=customFont)
failBtn.pack(side=tk.LEFT, padx=10)

# Create a StringVar to hold the dynamic text
prediction_text = tk.StringVar()
prediction_text.set("Draw a digit and press 'Predict'")

# Create the Label that will display the text
prediction_label = tk.Label(root, textvariable=prediction_text, font=("Helvetica", 16))
prediction_label.pack(pady=5)

# Create a string variable for the accuracy
accuracy = tk.StringVar()
accuracy.set("Accuracy: 0%")

# Creating the label to display the accuracy
accuracyLabel = tk.Label(root, textvariable=accuracy, font=("Helvetica", 16))
accuracyLabel.pack(pady=5)

root.mainloop()
