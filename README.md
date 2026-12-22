# MNIST neural networks

Implemented two fully connected neural networks in NumPy and trained them on MNIST using SGD.

- Classification: 784 → 30 → 10, sigmoid hidden layer, softmax output and cross-entropy loss.
- Regression: 784 → 30 → 1, linear output, target = digit / 10 and mean squared error.

In the notebook, the input pixels are standardized using the mean and standard deviation of the training data.

## Classification

![Test accuracy against training steps](figures/test-accuracy.png)

Test accuracy reaches about 96.5% in the run above.

## Regression

![Training and test MSE](figures/regression-loss.png)

The test MSE of the neural network decreases to around 0.01. For comparison, linear regression, using all 60,000 training and validation images and a small ridge term (λ = 10⁻⁷), gives a test MSE of 0.0315. The neural network was trained on 50,000 images instead.

![Evolution of the prediction for an image of a four](figures/digit-four-regression.png)

Prediction of a digit 4 over the first 10 epochs. The true value is 0.4.

## Code

[mnist.ipynb](mnist.ipynb) contains the experiments and figures from previous local runs.

~~~sh
pip install -r requirements.txt
python src/mnist_classification_and_regression/run.py
python src/mnist_classification_and_regression/run2.py
python src/mnist_classification_and_regression/run_2a.py
~~~

For the scripts, place [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in `data/`. The notebook can download it.

PHY359, University of Toronto. Network structure and data loader adapted from [Michael Nielsen's sample code](https://github.com/mnielsen/neural-networks-and-deep-learning).
