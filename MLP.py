import numpy as np


class MLPClassifier:
    def __init__(self, input_size, hidden_size, learning_rate=0.01, epochs=1000, seed=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed

        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None

    def _initialize_parameters(self):
        np.random.seed(self.seed)

        self.W1 = np.random.randn(self.input_size, self.hidden_size) * 0.01
        self.b1 = np.zeros((1, self.hidden_size))

        self.W2 = np.random.randn(self.hidden_size, 1) * 0.01
        self.b2 = np.zeros((1, 1))

    def _sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def _relu(self, Z):
        return np.maximum(0, Z)

    def _relu_derivative(self, Z):
        return (Z > 0).astype(float)

    def _forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self._relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self._sigmoid(self.Z2)

        return self.A2

    def _compute_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        eps = 1e-15

        y_pred = np.clip(y_pred, eps, 1 - eps)
        loss = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        return loss

    def _backward(self, X, y_true):
        m = X.shape[0]

        dZ2 = self.A2 - y_true
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self._relu_derivative(self.Z1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.dW1 = dW1
        self.db1 = db1
        self.dW2 = dW2
        self.db2 = db2

    def _update_parameters(self):
        self.W1 -= self.learning_rate * self.dW1
        self.b1 -= self.learning_rate * self.db1
        self.W2 -= self.learning_rate * self.dW2
        self.b2 -= self.learning_rate * self.db2

    def fit(self, X, y, verbose=True):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).reshape(-1, 1)

        self._initialize_parameters()

        for epoch in range(self.epochs):
            y_pred = self._forward(X)
            loss = self._compute_loss(y, y_pred)
            self._backward(X, y)
            self._update_parameters()

            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.6f}")

        return self

    def predict_proba(self, X):
        X = np.array(X, dtype=float)
        return self._forward(X)

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)


def main():
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ])

    model = MLPClassifier(
        input_size=2,
        hidden_size=4,
        learning_rate=0.1,
        epochs=5000
    )

    model.fit(X, y, verbose=True)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    print("\nPredictions:")
    print(predictions)

    print("\nProbabilities:")
    print(probabilities)


if __name__ == "__main__":
    main()