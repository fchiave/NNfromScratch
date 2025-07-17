import numpy as np
import pickle as pkl
import matplotlib.pyplot as plt


def main():
    np.random.seed(0)

    # Using subset of mnist data set from keras.datasets
    with open("dataset/working_dataset", "rb") as input_file:
        (X_train, y_train), (X_test, y_test) = pkl.load(input_file)
    input_file.close()

    #X_train, y_train = preprocess_data(X_train, y_train)

    #train(X_train, y_train)

    model = np.load("model/model.npz")

    X_test, y_test = preprocess_data(X_test, y_test)

    test(model, X_test, y_test)

def preprocess_data(X, y):
    # Normalize data from 0-1 from 0-255
    X = X.astype(np.float32) / 255.0
    # Reformat data into input shape [1, n]
    X = X.reshape(X.shape[0], -1)

    # One-hot encode data for training labels
    num_classes = 10
    batch_size = len(y)

    y_vecs = np.zeros((batch_size, num_classes))
    y_vecs[np.arange(batch_size), y] = 1

    return X, y_vecs


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)  # avoid overflow in exp
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)


def cross_entropy_loss(y, p):  # Cross Entropy Loss function
    return - y * np.log(p) - (1 - y) * np.log(1 - p)


def cross_entropy_loss_derivative(y, p):
    # need to do work here
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def relu_derivative(z):
    return (z > 0).astype(float)

def test(model, X_test, y_test):
    W1 = model["W1"]
    b1 = model["b1"]
    W2 = model["W2"]
    b2 = model["b2"]

    _, _, _, a2 = forward_pass(X_test, W1, b1, W2, b2)

    y_pred = np.argmax(a2, axis=1)  # shape: [N]

    y_true = np.argmax(y_test, axis=1)  # shape: [N]

    accuracy = np.mean(y_pred == y_true)
    print(f"Training Accuracy: {accuracy * 100:.2f}%")

def train(X_train, y_train):
    n = X_train.shape[1]  # 0th layer has X_train.shape[1] neurons (784 for this example)
    m = 32  # First layer has 32 neurons
    p = 10  # Final layer has 10 neurons

    # Initialize random weight array for first layer according to input and network shape
    W1 = np.random.rand(n, m) * 0.001
    # Initialize zero bias vector for first layer according to network shape
    b1 = np.zeros((1, m))

    # Initialize random weight array for second layer according to network shape
    W2 = np.random.rand(m, p) * 0.001
    # Initialize zero bias vector for second layer according to network shape
    b2 = np.zeros((1, p))

    epochs = 200
    learning_rate = 0.01
    batch_size = 10
    N = X_train.shape[0]

    loss = []

    for epoch in range(epochs):
        print(epoch)
        for i in range(0, N, batch_size):
            ### Get training batch

            a0 = X_train[i:i + batch_size]
            y = y_train[i:i + batch_size]

            ### Forward Pass

            z1, a1, z2, a2 = forward_pass(a0, W1, b1, W2, b2)

            # Calculate loss on outputs
            loss.append(np.mean(cross_entropy_loss(y, a2)))

            ### Backpropagation

            gW2, gb2, gW1, gb1 = backpropagate(a0, W1, b1, z1, a1, W2, b2, z2, a2, y)

            ### Update weights scaled by learning_rate as per backpropagation calculations

            W1, b1, W2, b2 = update_weights_and_biases(W1, b1, W2, b2, gW1, gb1, gW2, gb2, learning_rate)

    # Save trained model
    np.savez("model/model.npz", W1=W1, b1=b1, W2=W2, b2=b2)

    plt.plot(range(len(loss)), loss)
    plt.xlabel("Batch Number")
    plt.ylabel("Average Loss")
    plt.show()


def forward_pass(a0, W1, b1, W2, b2):
    # use relu to get activation values of first layer - shape [batch_size, m]
    z1 = a0 @ W1 + b1
    a1 = relu(z1)

    # use sigmoid to get classification focused activation values of final layer - shape [batch_size, p]
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    return z1, a1, z2, a2


def update_weights_and_biases(W1, b1, W2, b2, gW1, gb1, gW2, gb2, learning_rate):
    # Output Layer
    W2 -= learning_rate * gW2
    b2 -= learning_rate * gb2
    # Hidden Layer
    W1 -= learning_rate * gW1
    b1 -= learning_rate * gb1

    return W1, b1, W2, b2


def backpropagate(a0, W1, b1, z1, a1, W2, b2, z2, a2, y):
    ## Gradient for W2 and b2

    # For the gradient values of the Loss function w.r.t. the second layer, we get:
    #   gW2 = partial deriv of Loss fn w.r.t. a2 * partial deriv of a2 w.r.t. z2 * partial deriv of z2 w.r.t. W2/b2
    # We will separate this equation as:
    #   delta2 = Error Signal = partial deriv of Loss fn w.r.t. a2 * partial deriv of a2 w.r.t. z2
    # that simplifies nicely to:
    delta2 = a2 - y  # Shape = [batch_size, 10]
    # and
    #   Upstream Weight Matrix = partial deriv of z2 w.r.t. W2 = a1
    a1 = a1  # Shape = [batch_size, 32]
    #   Note: The partial derivative of z2 w.r.t. b2 = 1

    # So the gradient of Loss functions w.r.t. W2 = (where x is the outer product)
    #   gW2 = Error Signal * Upstream Weight Matrix = delta2 x a1
    #   because of mathematical and implementation notation conflict, this works out to:
    gW2 = a1.T @ delta2  # Shape = [32, 10]

    # And the gradient of the Loss function w.r.t. b2
    #   gb2 = Error Signal * 1 = delta2 (see note above)
    # then we average across the entire batch
    gb2 = np.mean(delta2, axis=0, keepdims=True)  # Shape = [1, 10]

    ## Gradient for W1 and b1

    # For the gradient values of the Loss function w.r.t. the first layer, we get:
    #   gW1 = partial deriv of Loss fn w.r.t. a1 * partial deriv of a1 w.r.t. z1 * partial deriv of z1 w.r.t. W1/b1
    # We will separate this equation as:
    #   delta1 = Error Signal = partial deriv of Loss fn w.r.t. a1 * partial deriv of a1 w.r.t. z1
    #           This does not simplify as nicely, so we must calculate the:
    #       partial deriv of Loss fn w.r.t. a1:
    partial_L_a1 = delta2 @ W2.T  # Shape = [1, 32]
    #       And the partial deriv of a1 w.r.t. z1:
    partial_a1_z1 = relu_derivative(z1)  # Shape = [batch_size, 32]
    #   All together:
    delta1 = partial_L_a1 * partial_a1_z1  # Shape = [batch_size, 32]
    # and
    #   Upstream Weight Matrix = partial deriv of z1 w.r.t. W1 = a0
    a0 = a0  # Shape = [batch_size, 784]
    #   Note: The partial derivative of z1 w.r.t. b1 = 1

    # So the gradient of Loss functions w.r.t. W1 = (where x is the outer product)
    #   gW1 = Error Signal * Upstream Weight Matrix = delta1 x a0
    #   because of mathematical and implementation notation conflict, this works out to:
    gW1 = a0.T @ delta1  # Shape = [784, 32]

    # And the gradient of the Loss function w.r.t. b1 = (because the part deriv of z fn w.r.t. biases = 1)
    #   gb1 = Error Signal * 1 = delta1
    # then we average across the entire batch
    gb1 = np.mean(delta1, axis=0, keepdims=True)  # Shape = [1, 32]

    return gW2, gb2, gW1, gb1


def last_layer_backprop():
    """
    # Compute gradient of loss for each weight and bias
    dW2 = np.zeros((m, p))
    db2 = np.zeros((1, p))

    ### Between the hidden layer and the final layer:
    for neuron_idx in range(p):
        for weight_idx in range(m):
            # Calculate the gradient based on the loss function
            # Derivative of Loss function with respect to activations of final layer
            dL = -y[neuron_idx] / a2[0][neuron_idx] + (1 - y[neuron_idx]) / (1 - a2[0][neuron_idx])
            # Derivative of activations of final layer with respect to z (stuff inside the activation function)
            da = a2[0][neuron_idx] * (1 - a2[0][neuron_idx])
            # Derivative of z (stuff inside the activation function) with respect to weight from weight_idx to neuron_idx
            dz = a1[0][weight_idx]

            # Combine to get weight gradient and bias gradient
            wg = dL * da * dz
            bg = dL * da

            dW2[weight_idx][neuron_idx] = wg
            db2[0][neuron_idx] = bg

            # OR if we simplify equations
            error_term = a2[0][neuron_idx] - y[neuron_idx]

            activation = a1[0][neuron_idx]

            wg = error_term * activation
            bg = error_term

            dW2[weight_idx][neuron_idx] = wg
            db2[0][neuron_idx] = bg
    """


if __name__ == "__main__":
    main()
