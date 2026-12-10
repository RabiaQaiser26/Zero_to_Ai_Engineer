import numpy as np 
x = np.array([[1, 2], [5, 6], [2, 3], [8, 8]])
y = np.array([[0], [1], [0],[1]])
print (x.shape, y.shape)
def sigmoid (z):
    return 1/( 1+ np.exp(-z))
weight= np.array([[0.5],[0.5]])
bias = -1.0
score = np.dot(x,weight) + bias
prediction = sigmoid(score)
print("Prediction:\n", prediction)
learning_rate = 0.1
for  epoch in range (1 , 1001):
    score = np.dot(x,weight)+bias
    prediction = sigmoid(score)
    error = prediction -y 
    d_scores = error * prediction * (1 - prediction)
    d_weight = np.dot(x.T, d_scores) / len(x)
    d_bias = np.mean(d_scores)
    weight = weight - (learning_rate * d_weight)
    bias = bias - (learning_rate * d_bias)
print("\\nFinal Predictions (After 1000 Epochs Training):")
print(np.round(prediction, 4))
new_student = np.array([[6, 3]])
new_score = np.dot(new_student, weight) + bias
new_prediction = sigmoid(new_score)
print("\\n--- Unseen Student Test ---") 
print("Study: 6 hrs, Sleep: 3 hrs") 
print("Pass Probability:", np.round(new_prediction, 4))
if new_prediction > 0.5: 
    print("Decision: PASS 🎉")
else: 
    print("Decision: FAIL ❌")
