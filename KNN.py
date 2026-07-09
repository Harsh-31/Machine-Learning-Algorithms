import math

# euclidean distance 
def euclidean_distance(x1, x2):
    total = 0
    for i in range(len(x1)):
        total += (x1[i] - x2[i]) ** 2
    return math.sqrt(total)

    

# find k-nearest neighbours
def find_k_nearest_neighbours(X_train, Y_train, test_point, k):
    distance = []

    for i in range(len(X_train)):
        dist = euclidean_distance(X_train[i], test_point)
        distance.append((dist, Y_train[i]))

    # sort the distance basd on distance value
    distance.sort(key=lambda x: x[0])

    # get the k-nearest neighbours
    k_nearest_neighbours = distance[:k]

    return k_nearest_neighbours

# predict class for one test point
def predict_one_test_point(X_train, Y_train, test_point, k):
    k_nearest = find_k_nearest_neighbours(X_train, Y_train, test_point, k)

    counts = {}

    for i in range(len(k_nearest)):
        label = k_nearest[i][1]
        if label in counts:
            counts[label] += 1
        else:
            counts[label] = 1

    # find label with maximum count
    max_count = -1
    predicted_label = None

    for label in counts:
        if counts[label] > max_count:
            max_count = counts[label]
            predicted_label = label

    return predicted_label

# predict for all test points
def generate_predictions(X_train, Y_train, X_test, k):
    predictions = []

    for test_point in X_test:
        prediction = predict_one_test_point(X_train, Y_train, test_point, k)
        predictions.append(prediction)

    return predictions   

# compute loss for classfication
# here loss means= = number of wrong predictions / total number of predictions

def compute_loss(predictions, Y_test):
    total_error = 0
    for i in range(len(Y_test)):
        if predictions[i] != Y_test[i]:
            total_error += 1

    return total_error / len(Y_test)

# train the model
def train_knn(X_train, Y_train):
    return X_train, Y_train

# main function
if __name__ == "__main__":
    X_train = [
    [1, 5],
    [2, 6],
    [3, 7],
    [6, 9],
    [7, 10]
]
    Y_train = [0, 0, 0, 1, 1]

    X_test = [[4, 8], [5, 9]]
    Y_test = [0, 1]

    # train KNN
    X_train, Y_train = train_knn(X_train, Y_train)

    # predict
    test_predictions = generate_predictions(X_train, Y_train, X_test, k = 3)

    # compute loss
    test_loss = compute_loss(test_predictions, Y_test)

    print("Test Predictions: ", test_predictions)
    print("True Values: ", Y_test)
    print("Test Loss: ", test_loss)

