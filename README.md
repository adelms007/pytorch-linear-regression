# Linear Regression with PyTorch Tensors & Autograd

A clean, production-grade implementation of a multiple linear regression model built completely from scratch using **PyTorch Tensors** and **Autograd**. This project uses the classic **California Housing Dataset** to predict house values and serves as an excellent foundation for understanding the mechanics of gradient descent and automatic differentiation without using high-level abstractions like `torch.nn` or `torch.optim`.

---

## 🚀 Key Features

* **No Black Boxes:** Implements the manual forward pass ($XW + b$) and parameter optimization updates natively.
* **Autograd Mechanics:** Leverages PyTorch's automatic differentiation graph (`loss.backward()`) to calculate precise partial derivatives.


---

## 🛠️ Mathematics & Architecture

The model solves for a multi-variable linear equation:

$$\hat{y} = X \cdot W + b$$

Where:
* $X$ is the input feature matrix of shape $[N, \text{features}]$.
* $W$ is the weight column vector of shape $[\text{features}, 1]$, initialized randomly using a standard normal distribution.
* $b$ is the bias scalar initialized to zero.

### Gradient Descent Step
The parameters are iteratively optimized using full Batch Gradient Descent.