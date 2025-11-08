import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load the data from the pickle file.
data_dict = pickle.load(open('data.pickle', 'rb'))

# Your data has lists of varying lengths.
# We need to find the longest list and pad all other lists with zeros.

data = data_dict['data']
labels = data_dict['labels']

# 1. Find the maximum length of any list in the data.
max_len = 0
for d in data:
    if len(d) > max_len:
        max_len = len(d)

# 2. Pad all lists with zeros to match the maximum length.
# This ensures a consistent, rectangular shape for the NumPy array.
padded_data = []
for d in data:
    # Add zeros to the end of the list until it reaches max_len.
    padded_list = d + [0] * (max_len - len(d))
    padded_data.append(padded_list)

# 3. Convert the list of lists into a NumPy array.
# This will now work without the ValueError.
data_array = np.asarray(padded_data)

labels_array = np.asarray(labels)

# Split the data into training and testing sets.
x_train, x_test, y_train, y_test = train_test_split(data_array, labels_array, test_size=0.2, shuffle=True, stratify=labels_array)

# Initialize and train the RandomForestClassifier.
model = RandomForestClassifier(n_estimators=100)
model.fit(x_train, y_train)

# Evaluate the model's accuracy on the test set.
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly!'.format(score * 100))

# Save the trained model to a pickle file.
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print("Model saved to model.p")