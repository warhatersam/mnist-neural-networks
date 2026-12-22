# MNIST neural networks

I trained two fully connected networks in NumPy on MNIST: a digit classifier with softmax and cross-entropy, and a scalar regressor that predicts the digit divided by ten. I tracked loss and predictions over training and compared the regression with a linear baseline.

The linear fit on 60,000 images gives test MSE 0.0315. The neural runs use 50,000 training images, so this is not a matched-data comparison.

Open `mnist.ipynb` in Colab or Jupyter to run the standardized-input experiments and see the saved plots. The original local training scripts are in `src/`.

```sh
pip install -r requirements.txt
python src/mnist_classification_and_regression/run.py
python src/mnist_classification_and_regression/run2.py
python src/mnist_classification_and_regression/run_2a.py
```

The scripts expect [mnist.pkl.gz](https://raw.githubusercontent.com/mnielsen/neural-networks-and-deep-learning/master/data/mnist.pkl.gz) in `data/`. The notebook can download it.

Based on PHY359 coursework at U of T. The original network structure and MNIST loader draw on [Michael Nielsen's code](https://github.com/mnielsen/neural-networks-and-deep-learning).
