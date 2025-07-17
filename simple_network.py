from audioop import cross

import numpy as np
import pickle as pkl


def main():
    np.random.seed(0)

    # Using subset of mnist data set from keras.datasets
    with open("dataset/working_dataset", "rb") as input_file:
        (X_train, y_train) = pkl.load(input_file)
    input_file.close()

    X_train, y_train = preprocess_data(X_train, y_train)

    work(X_train, y_train)


def preprocess_data(X, y):
    # Normalize data from 0-1 from 0-255
    X = X.astype(np.float32) / 255.0
    # Reformat data into input shape [1, n]
    X = X.reshape(X.shape[0], 1, -1)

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

def cross_entropy_loss(y, p): # Cross Entropy Loss function
    return - y * np.log(p) - (1 - y) *np.log(1 - p)

def cross_entropy_loss_derivative(y, p):
    # need to do work here
    return y * np.log(p) + (1 - y) *np.log(1 - p)

def relu_derivative(z):
    return (z > 0).astype(float)

def work(X_train, y_train):
    inp = X_train

    n = X_train.shape[2]  # 0th layer has X_train.shape[2] neurons (784 for this example)
    m = 32  # First layer has 32 neurons
    p = 10  # Final layer has 10 neurons

    a0 = inp[0]  # Set working data while I learn
    y = y_train[0]

    W1 = np.random.rand(n, m) * 0.001  # Initialize random weight array for first layer according to input and network shape
    b1 = np.zeros((1,m))    # Initialize zero bias vector for first layer according to network shape

    W2 = np.random.rand(m, p) * 0.001  # Initialize random weight array for second layer according to network shape
    b2 = np.zeros((1,p))    # Initialize zero bias vector for second layer according to network shape

    # for simplicity, starting with only one input image

    # Do calculations to get output

    # use relu to get activation values of first layer - shape [1, m]
    z1 = a0 @ W1 + b1
    a1 = relu(z1)

    # use sigmoid to get classification focused activation values of final layer - shape [1, p]
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # Calculate loss on outputs
    loss = cross_entropy_loss(y, a2)

    # Compute gradient of loss for each weight and bias

    ### Between the hidden layer and the final layer:

    # Simplifying the gradient equations, we get:
    #   partial deriv of the activation fn * partial deriv of Loss = a(l) - y : Shape = [1, 10]
    out_errors2 = a2 - y
    #   partial deriv of z fn = a(l-1) : Shape = [1, 32]
    a1 = a1

    # So the gradient of Loss functions w.r.t. weights = (where x is the outer product)
    #   part deriv of Loss * part deriv of  activation fn * part deriv of z fn = activations x output_errors
    dW2 = a1.T @ out_errors2 # Shape =  [32,1] * [1,10] = [32, 10]
    # And the gradient of the Loss function w.r.t. biases = (because the part deriv of z fn w.r.t. biases = 1)
    #   part deriv of Loss * part deriv of activation fn * 1
    db2 = out_errors2 # Shape = [1, 10]

    ### Between input layer and hidden layer:
    out_errors1 = W2 #@



    print(dW2)
    print(db2)



def last_layer_backprop():
    '''
        for neuron_idx in range(p):
            for weight_idx in range(m):
                # Calculate the gradient based on the loss function
                # Derivative of Loss function with respect to activations of final layer
                dL = -y[neuron_idx]/a2[0][neuron_idx] + (1-y[neuron_idx])/(1-a2[0][neuron_idx])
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
        '''

if __name__ == "__main__":
    main()
