# generate predictioons
def generate_predictions(X, weight, bias):
    predictions = []
    for item in X:
        prediction = weight * item + bias
        predictions.append(prediction)
    return predictions

# mean squared error loss function
def compute_loss(predictions, Y):
    total_error = 0
    for item in range(len(Y)):
        total_error += (predictions[item] - Y[item]) ** 2
    return total_error / len(Y) 

# compute gradients
def compute_gradients(X, Y, predictions):
    n = len(X)

    dw = 0
    db = 0

    for i in range(n):
        error = predictions[i] - Y[i]
        dw = dw + (error * X[i])
        db = db + error 

    dw = (2 / n) * dw
    db = (2 / n) * db

    return dw, db

# function to train the model
def train_linear_regression(X, Y, learning_rate = 0.01, epochs = 1000):
    weight = 0
    bias = 0

    for epoch in range(epochs):

        # step-1: predict
        predictions = generate_predictions(X, weight, bias)

        # step-2: compute loss
        loss = compute_loss(predictions, Y)

        #step-3: compute gradients
        weight_gradient, bias_gradient = compute_gradients(X, Y, predictions)

        # step-4: update parameters
        weight = weight - learning_rate * weight_gradient
        bias = bias - learning_rate * bias_gradient

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss}, Weight = {weight}, Bias = {bias}")

    return weight, bias

# main function
if __name__ == "__main__":
    # dataset
    X_train = [1, 2, 3]
    Y_train = [2, 4, 6]

    X_test = [4, 5]
    Y_test = [8, 10]


    # train the model 
    weight, bias = train_linear_regression(X_train, Y_train, learning_rate = 0.01, epochs = 1000)
    
    # test the model
    test_predictions = generate_predictions(X_test, weight, bias)

    # evaluate the model
    test_loss = compute_loss(test_predictions, Y_test)

    print(f"Test Predictions: {test_predictions}")
    print(f"True Values: {Y_test}")
    print(f"Test Loss: {test_loss}")



















