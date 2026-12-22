# Fit MNIST linear regression with a small ridge term and report test MSE.

"""Linear regression on all 60,000 MNIST training images."""

import numpy as np
import sys
from pathlib import Path

# Find the shared modules in src when running this file directly.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import mnist_loader


if __name__ == "__main__":
    # Combine the loader's training and validation splits.
    # Keep the test set separate from fitting and preprocessing statistics.
    train, validation, test = mnist_loader.load_data()
    X_train = np.concatenate((train[0], validation[0]), axis=0).astype(np.float64)
    digits_train = np.concatenate((train[1], validation[1]))
    X_test = test[0].astype(np.float64)
    digits_test = test[1]

    # This loader already supplies pixels scaled to approximately [0, 1].
    # Use one global training mean and standard deviation for both sets.
    mean = X_train.mean()
    std = X_train.std()
    X_train -= mean
    X_train /= std
    X_test -= mean
    X_test /= std

    # Each image has one scalar target: digit / 10.
    y_train = digits_train.reshape(-1, 1) / 10.0
    y_test = digits_test.reshape(-1, 1) / 10.0

    # One image per row; the leading 1 multiplies the bias parameter.
    Phi_train = np.concatenate(
        (np.ones((len(X_train), 1)), X_train), axis=1
    )
    Phi_test = np.concatenate(
        (np.ones((len(X_test), 1)), X_test), axis=1
    )

    ridge = 1e-7
    A = Phi_train.T @ Phi_train
    rhs = Phi_train.T @ y_train

    # Solve the normal equations instead of explicitly forming an inverse.
    # The small ridge term handles redundant pixel features.
    theta = np.linalg.solve(A + ridge * np.eye(A.shape[0]), rhs)

    z_test = Phi_test @ theta
    test_mse = np.mean((z_test - y_test) ** 2)

    print("Training images:", len(X_train))
    print("Test images:", len(X_test))
    print("Parameter count (including bias):", len(theta))
    print("Ridge parameter:", ridge)
    print("Linear regression test MSE:", test_mse)

