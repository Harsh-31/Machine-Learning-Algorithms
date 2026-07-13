class Perceptron:

    def __init__(self, learning_rate=0.1, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0

    def compute_linear_output(self, x):
        linear_output = self.bias

        for i in range(len(x)):
            linear_output += self.weights[i] * x[i]

        return linear_output

    def apply_activation(self, linear_output):
        if linear_output >= 0:
            return 1
        else:
            return 0

    def forward(self, x):
        linear_output = self.compute_linear_output(x)
        prediction = self.apply_activation(linear_output)
        return prediction

    def update_parameters(self, x, y_true, y_pred):

        error = y_true - y_pred

        for i in range(len(x)):
            self.weights[i] += self.learning_rate * error * x[i]

        self.bias += self.learning_rate * error

    def fit(self, X, Y):

        num_samples = len(X)
        num_features = len(X[0])

        self.weights = [0.0] * num_features
        self.bias = 0.0

        for epoch in range(self.epochs):

            total_errors = 0

            for i in range(num_samples):

                x = X[i]
                y_true = Y[i]

                y_pred = self.forward(x)

                if y_pred != y_true:
                    self.update_parameters(x, y_true, y_pred)
                    total_errors += 1

            print(f"Epoch {epoch + 1} | Errors = {total_errors}")

            if total_errors == 0:
                print("Training converged.")
                break

    def predict(self, X):

        predictions = []

        for x in X:
            prediction = self.forward(x)
            predictions.append(prediction)

        return predictions


def main():

    X_train = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]

    Y_train = [0, 0, 0, 1]

    model = Perceptron(
        learning_rate=0.1,
        epochs=20
    )

    model.fit(X_train, Y_train)

    predictions = model.predict(X_train)

    print("\nFinal Weights :", model.weights)
    print("Final Bias    :", model.bias)

    print("\nPredictions :", predictions)
    print("Actual Labels:", Y_train)

    new_sample = [[1, 1]]

    prediction = model.predict(new_sample)

    print("\nPrediction for", new_sample[0], "=", prediction[0])


if __name__ == "__main__":
    main()