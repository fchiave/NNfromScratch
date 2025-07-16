from keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np
import pickle as pkl

import simple_network

# Load the full MNIST dataset
# (X_train, y_train), (x_test, y_test) = mnist.load_data()

# with open("dataset/working_dataset", "wb") as output_file:
#     pkl.dump((X_train[:50], y_train[:50]), output_file)
# output_file.close()

# Using subset of mnist data set from keras.datasets
with open("dataset/working_dataset", "rb") as input_file:
    (X_train, y_train) = pkl.load(input_file)
input_file.close()

# Format Data as Input

# Reformat data into input shape [1, n]
X_train_flat = X_train.reshape(X_train.shape[0], -1)

simple_network.work(X_train_flat, y_train)


'''
# Print 4 images in a row
plt.figure(figsize=(10, 5))
for i in range(4):
    plt.subplot(1, 4, i+1)
    plt.imshow(X_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.tight_layout()
plt.show()
'''