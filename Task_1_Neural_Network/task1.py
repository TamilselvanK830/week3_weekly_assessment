import numpy as np
import matplotlib.pyplot as plt
import torch
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
y = np.array([[0], [1], [1], [0]])
def relu(x):
    return np.maximum(0, x)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
def cross_entropy(y_true, y_pred):
    epsilon = 1e-7
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

print("ReLU:", relu(np.array([-2, 0, 2])))
print("Sigmoid:", sigmoid(np.array([0, 1, 2])))
print("Softmax:", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))
print("MSE:", mse(np.array([1, 0]), np.array([0.8, 0.2])))
print("Cross Entropy:", cross_entropy(
    np.array([[1], [0]]),
    np.array([[0.9], [0.1]])
))

np.random.seed(0)
W1 = np.random.randn(2, 4) * 0.5
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 5000

loss_history = []

for epoch in range(epochs):
    hidden_input = np.dot(X, W1) + b1
    hidden_output = relu(hidden_input)
    final_input = np.dot(hidden_output, W2) + b2
    predictions = sigmoid(final_input)
    loss = cross_entropy(y, predictions)
    loss_history.append(loss)
    output_error = (predictions - y) / len(y)
    dW2 = np.dot(hidden_output.T, output_error)
    db2 = np.sum(output_error, axis=0, keepdims=True)
    hidden_error = np.dot(output_error, W2.T)
    hidden_error = hidden_error * (hidden_input > 0)
    dW1 = np.dot(X.T, hidden_error)
    db1 = np.sum(hidden_error, axis=0, keepdims=True)
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    if (epoch + 1) % 1000 == 0:
        print("Epoch:", epoch + 1, "Loss:", round(loss, 4))
hidden_output = relu(np.dot(X, W1) + b1)
predictions = sigmoid(np.dot(hidden_output, W2) + b2)

print("\nXOR Predictions:")
print(np.round(predictions.flatten(), 2))
plt.plot(loss_history)
plt.title("XOR Neural Network Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.grid()
plt.savefig("loss_curve.png")
plt.show()
def train_with_lr(lr):
    np.random.seed(0)
    w1 = np.random.randn(2, 4) * 0.5
    b1 = np.zeros((1, 4))
    w2 = np.random.randn(4, 1) * 0.5
    b2 = np.zeros((1, 1))
    losses = []
    for epoch in range(5000):
        h_input = np.dot(X, w1) + b1
        h_output = relu(h_input)
        output = sigmoid(np.dot(h_output, w2) + b2)
        loss = cross_entropy(y, output)
        losses.append(loss)
        error = (output - y) / len(y)
        dw2 = np.dot(h_output.T, error)
        db2 = np.sum(error, axis=0, keepdims=True)
        hidden_error = np.dot(error, w2.T)
        hidden_error *= (h_input > 0)
        dw1 = np.dot(X.T, hidden_error)
        db1 = np.sum(hidden_error, axis=0, keepdims=True)
        w1 -= lr * dw1
        b1 -= lr * db1
        w2 -= lr * dw2
        b2 -= lr * db2
    return losses
loss_slow = train_with_lr(0.01)
loss_fast = train_with_lr(5)

plt.plot(loss_history, label="Learning Rate 0.5")
plt.plot(loss_slow, label="Learning Rate 0.01")
plt.plot(loss_fast, label="Learning Rate 5")
plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("learning_rate_comparison.png")
plt.show()
w = 1
x = 2
b = 0
t = 10

prediction = w * x + b
loss = (prediction - t) ** 2

dw = 2 * (prediction - t) * x
db = 2 * (prediction - t)

print("\nManual Gradient:")
print("Loss:", loss)
print("dw:", dw)
print("db:", db)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
x = torch.tensor(2.0)
t = torch.tensor(10.0)
loss = (w * x + b - t) ** 2
loss.backward()
print("\nPyTorch Autograd:")
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())