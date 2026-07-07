import math
# generate predictioons
def generate_predictions(X, weight, bias):
    predictions = []
    for item in X:
        linear_output = weight * item + bias
        prediction = 1 / (1 + math.exp(-linear_output))
        predictions.append(prediction)
    return predictions

# binary entropy loss function
def compute_loss(predictions, Y):
    total_error = 0
    for item in range(len(Y)):
        total_error += -(Y[item] * math.log(predictions[item]) + (1 - Y[item]) * math.log(1 - predictions[item]))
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

    dw =  dw / n
    db =  db / n

    return dw, db

# function to train the model
def train_logistic_regression(X, Y, learning_rate = 0.01, epochs = 10000):
    weight = 0
    bias = 0

    for epoch in range(epochs):

        # step-1: predict
        predictions = generate_predictions(X, weight, bias)

        # step-2: compute loss
        loss = compute_loss(predictions, Y)

        # step-3: compute gradients
        weight_gradient, bias_gradient = compute_gradients(X, Y, predictions)

        # step-4: update parameters
        weight = weight - learning_rate * weight_gradient
        bias = bias - learning_rate * bias_gradient

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss}, Weight = {weight}, Bias = {bias}")

    return weight, bias

# predict class labels based on a threshold
def predict_class_labels(X, weight, bias, threshold):
    labels = []
    predict_labels = generate_predictions(X, weight, bias)
    for label in predict_labels:
        if label >= threshold:
            labels.append(1)
        else:
            labels.append(0)
    return labels


# main function
if __name__ == "__main__":
    # dataset
    X_train = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    Y_train = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1]

    X_test = [11, 12, 13, 14, 15]
    Y_test = [1, 0, 0, 1, 1]


    # train the model 
    weight, bias = train_logistic_regression(X_train, Y_train, learning_rate = 0.01, epochs = 10000)
    
    
    # test the model by predicting class labels based on threshold 
    # and by evaluating the loss using probabilities

    test_predictions = predict_class_labels(X_test, weight, bias, threshold=0.5)

    # Evaluate the loss using probabilities
    test_probabilities = generate_predictions(X_test, weight, bias)
    test_loss = compute_loss(test_probabilities, Y_test)

    # evaluate the classification accuracy using the predicted class labels and the true labels
    correct = 0
    for i in range(len(Y_test)):
        if test_predictions[i] == Y_test[i]:
            correct += 1

    accuracy = correct / len(Y_test)

    print("Accuracy:", accuracy)
    print(f"Test Predictions: {test_predictions}")
    print(f"True Values: {Y_test}")
    print(f"Test Loss: {test_loss}")



















