import numpy as np

def work(X_train, y_train):
    input = X_train
    n = X_train[0].shape # 0th layer as X_train[0].shape neurons (784 for this example)
    m = 32 # First layer has 32 neurons
    W1 = np.random.rand(n, m) # Initialize random weight array for first layer according to input and network shape
    b1 = np.random.rand(1, m) # Initialize random bias vector for first layer according to network shape
    p = 10 # Final layer has 10 neurons
    W2 = np.random.rand(n, p) # Initialize random weight array for second layer according to input and network shape
    b2 = np.random.rand(1, p) # Initialize random bias vector for second layer according to network shape

    # for simplicity, starting with only one input image

    # Do calculations to get output


    # Calculate loss on outputs

    # Compute gradient of loss for each weight and bias