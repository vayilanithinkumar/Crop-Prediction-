#import pandas as pd
#from sklearn.preprocessing import StandardScaler
#from sklearn.model_selection import train_test_split
#from sklearn.ensemble import RandomForestClassifier
import pickle
# #
# # Load the csv file
# df = pd.read_csv('Crop_recommendation.csv')
# #
# print(df.head())
#
# X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
# y = df["label"]
#
# # split the dataset into train and test
# X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=42)
#
# # Feature Scaling
# sc = StandardScaler()
# X_train = sc.fit_transform(X_train)
# X_test = sc.transform(X_test)
#
# # Initiate the model
# classifier = RandomForestClassifier()
#
# # Fit the model
#classifier.fit(X_train, y_train)
#
# # Make pickle file of your model
# pickle.dump(classifier, open("model.pkl", "wb"))

# Import necessary Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Load the csv file
data = pd.read_csv('Crop_recommendation.csv')

# Split the data into features and labels
X = data.iloc[:,:-1]
y = data.iloc[:,-1]

# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, random_state=42)

# Create the model
model = RandomForestClassifier()

# Train the model
model.fit(X_train, y_train)

# Make predictions on test data
# predictions = model.predict(X_test)
pickle.dump(model, open("model.pkl", "wb"))

# Evaluate the model
# accuracy = model.score(X_test, y_test)
# print('Accuracy:', accuracy)

# Example usage: predict crop for a new set of features
# new_features = [[ 90,42,43,20.87974371,82.00274423,6.502985292000001,202.9355362]]
# predicted_crop = model.predict(new_features)
#print("predicted crop:", predicted_crop)
