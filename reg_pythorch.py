import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

housing = fetch_california_housing()
X, y = housing.data, housing.target.reshape(-1, 1) 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)


torch.manual_seed(42) 

n_features = X_train_t.shape[1]

W = torch.randn(n_features, 1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)

learn_rate = 0.1
n_epoch = 1000
for i in range (0,n_epoch):
    pred = X_train_t @ W + b

    loss = torch.mean((pred - y_train_t) ** 2)
    loss.backward()

    with torch.no_grad():
        W -= learn_rate * W.grad
        b -= learn_rate * b.grad
        W.grad.zero_()
        b.grad.zero_()

with torch.no_grad():
    test_predictions = X_test_t @ W + b
    test_loss = torch.mean((test_predictions - y_test_t) ** 2)

print(f"Final Test MSE: {test_loss.item():.4f}")