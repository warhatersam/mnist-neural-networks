# Predict digit / 10 with MSE and plot losses and scalar predictions.

import sys
from pathlib import Path

# Find the shared modules in src when running this file directly.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import mnist_loader
import network5
import random
import numpy as np
import matplotlib.pyplot as plt

training_data, validation_data, test_data = mnist_loader.load_data_wrapper()
# Convert each digit to the scalar target digit / 10.
training_data = [(x, np.argmax(y) / 10.0) for x, y in training_data]
validation_data = [(x, y / 10.0) for x, y in validation_data]
test_data = [(x, y / 10.0) for x, y in test_data]
net = network5.Network([784, 30, 1])

batch_size = 10
learning_rate = 0.1

def training(epochs):
    for epoch in range(epochs):
        random.shuffle(training_data)
        loss_sum = 0
        for start in range(0, len(training_data), batch_size):
            batch = training_data[start:start + batch_size]
            loss = net.update_parameters(batch, learning_rate)
            loss_sum += loss * len(batch)
        avg_training_loss = loss_sum / len(training_data)
        print("Finished epoch", epoch + 1, "training loss:", avg_training_loss)
        return avg_training_loss

def calculate_test_loss():
    loss_sum = 0
    for x, y in test_data:
        final_z = net.feedforward(x)
        loss = net.MSE_for_single_datapoint(y, final_z)[0]
        loss_sum += loss

    avg_loss = loss_sum / len(test_data)
    print("Test MSE:", avg_loss)
    return avg_loss

if __name__ == "__main__":
    total_epoch = 30
    record_every = 500
    early_epoch_count = 2

    steps_per_epoch = (
                              len(training_data) + batch_size - 1
                      ) // batch_size
    early_step_limit = early_epoch_count * steps_per_epoch

    training_steps = []
    training_losses = []
    test_losses = []

    # Part 1(c): edit this list with test-image indices (not digit labels).
    tracked_indices = [3, 6, 8, 9]
    prediction_steps = []
    prediction_history = [[] for _ in tracked_indices]

    step = 0

    for epoch in range(total_epoch):
        random.shuffle(training_data)

        for start in range(0, len(training_data), batch_size):
            batch = training_data[start:start + batch_size]
            net.update_parameters(batch, learning_rate)
            step += 1

            final_step = (
                    epoch == total_epoch - 1
                    and start + batch_size >= len(training_data)
            )

            if step % record_every == 0 or final_step:
                # Training loss at the current, fixed parameters.
                loss_sum = 0.0

                for x, y in training_data:
                    final_z = net.feedforward(x)
                    loss = net.MSE_for_single_datapoint(y, final_z)[0]
                    loss_sum += loss

                training_loss = loss_sum / len(training_data)

                # Test loss.
                test_loss = calculate_test_loss()

                training_steps.append(step)
                training_losses.append(training_loss)
                test_losses.append(test_loss)

                # Part 1(c): track only the first 10 epochs.
                if step <= 10 * steps_per_epoch:
                    prediction_steps.append(step)
                    for position, image_index in enumerate(tracked_indices):
                        x, y = test_data[image_index]
                        prediction = net.feedforward(x).item()
                        prediction_history[position].append(prediction)

                print(
                    "Step:", step,
                    "Training loss:", training_loss,
                    "Test loss:", test_loss
                )

        print("Finished epoch", epoch + 1)

    # Part 1(c): early measurements.
    early_count = sum(
        recorded_step <= early_step_limit
        for recorded_step in training_steps
    )

    early_steps = training_steps[:early_count]
    early_training = training_losses[:early_count]
    early_test = test_losses[:early_count]

    # Early loss.
    plt.figure()
    plt.plot(early_steps, early_training, label="Training loss")
    plt.plot(early_steps, early_test, label="Test loss")
    plt.yscale("log")
    plt.xlabel("Training step")
    plt.ylabel("Mean squared error")
    plt.title(f"Loss: first {early_epoch_count} epochs")
    plt.legend()
    plt.tight_layout()

    # Whole training history: loss.
    plt.figure()
    plt.plot(training_steps, training_losses, label="Training loss")
    plt.plot(training_steps, test_losses, label="Test loss")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Training step")
    plt.ylabel("Mean squared error")
    plt.title("Loss: all epochs")
    plt.legend()
    plt.tight_layout()

    # Part 1(c): scalar predictions for selected images, up to epoch 10.
    for position, image_index in enumerate(tracked_indices):
        if not prediction_steps:
            continue
        target = test_data[image_index][1]

        plt.figure()
        plt.plot(prediction_steps, prediction_history[position],
                 label="Predicted value")
        plt.axhline(target, color="black", linestyle="--",
                    label=f"Target: {target:.1f}")
        plt.xlabel("Training step")
        plt.ylabel("Predicted digit / 10")
        plt.title(f"Image {image_index}, digit {round(target * 10)}: first 10 epochs")
        plt.legend()
        plt.tight_layout()

    plt.show()
