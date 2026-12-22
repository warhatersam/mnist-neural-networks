# MNIST neural networks

I trained two fully connected NumPy networks with one hidden layer of 30 units. One classifies digits with softmax and cross-entropy; the other fits a scalar target, digit / 10, using mean squared error.

## What I found

![MNIST test accuracy over training steps](figures/test-accuracy.png)

In this run, the classifier went from about 85% at the first recorded step to about 96.5% test accuracy. It improved overall, but not every time I measured it.

![Training and test MSE for the scalar regressor](figures/regression-loss.png)

The regressor's test MSE fell from about 0.04 to about 0.01. The linear fit gives 0.0315 test MSE with a ridge penalty of 1e-7. The two runs used different training-set sizes (50,000 for the network, 60,000 for the linear fit), so that is not a matched-data comparison.

![Scalar prediction approaching 0.4 for one digit four](figures/digit-four-regression.png)

For this image of a 4, the prediction starts near 0.8 and moves toward 0.4 over ten epochs, with noticeable swings between measurements.

## Run it

Open [mnist.ipynb](mnist.ipynb) in Colab or Jupyter for the standardized-input experiments. The plots above are from earlier local runs, not a fresh run of the notebook.

~~~sh
pip install -r requirements.txt
python src/mnist_classification_and_regression/run.py
python src/mnist_classification_and_regression/run2.py
python src/mnist_classification_and_regression/run_2a.py
~~~

The scripts expect [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in data/. The notebook can download it.

Based on PHY359 coursework at U of T. The original network structure and MNIST loader draw on [Michael Nielsen's code](https://github.com/mnielsen/neural-networks-and-deep-learning).
