# generate predictioons
def generate_predictions(X, weight, bias):
    predictions = []
    for item in X:
        prediction = weight * item + bias
        predictions.append(prediction)
    return predictions

# hinge loss function with L2 Regularization
def compute_loss(predictions, Y, weight, C = 1.0):
    n = len(Y)

    hinge_loss = 0
    for item in range(n):
        hinge_loss += max(0, 1 - Y[item] * predictions[item])
    
    hinge_loss = hinge_loss / n
    regularization_loss = (1/2) * (weight ** 2)
    total_loss = regularization_loss + C * hinge_loss
    return total_loss

# compute gradients
def compute_gradients(X, Y, predictions, weight, C = 1.0):
    n = len(X)

    dw = weight
    db = 0

    for i in range(n):
        if Y[i] * predictions[i] < 1:
            dw -= (C / n) * Y[i] * X[i]
            db -= (C / n) * Y[i]

    return dw, db

# function to train the model
def train_svm(X, Y, learning_rate = 0.01, epochs = 1000, C = 1.0):
    weight = 0
    bias = 0

    for epoch in range(epochs):

        # step-1: predict
        predictions = generate_predictions(X, weight, bias)

        # step-2: compute loss
        loss = compute_loss(predictions, Y, weight, C)

        #step-3: compute gradients
        weight_gradient, bias_gradient = compute_gradients(X, Y, predictions, weight, C)

        # step-4: update parameters
        weight = weight - learning_rate * weight_gradient
        bias = bias - learning_rate * bias_gradient

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss}, Weight = {weight}, Bias = {bias}")

    return weight, bias

# predict class labels 
def predict_class_labels(X, weight, bias):
    labels = []
    scores = generate_predictions(X, weight, bias)
    for score in scores:
        if score >= 0:
            labels.append(1)
        else:
            labels.append(-1)
    return labels

# main function
if __name__ == "__main__":
    # dataset
    X_train = [1, 2, 3, 4]
    Y_train = [-1, 1, -1, 1]

    X_test = [5, 6]
    Y_test = [1, 1]


    # train the model 
    weight, bias = train_svm(X_train, Y_train, learning_rate = 0.01, epochs = 1000, C = 1.0)
    
    # test the model
    test_scores = generate_predictions(X_test, weight, bias)
    test_predictions = predict_class_labels(X_test, weight, bias)


    print(f"Test Predictions: {test_predictions}")
    print(f"True Values: {Y_test}")
    print(f"Test Scores: {test_scores}")



















