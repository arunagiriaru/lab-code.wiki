import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import pandas as pd
# Load the MNIST dataset
print(&quot;Loading MNIST dataset...&quot;)
try:
mnist = fetch_openml(&#39;mnist_784&#39;, version=1, as_frame=False)
X, y = mnist.data, mnist.target
except Exception as e:
print(f&quot;Error loading dataset: {e}&quot;)
raise
# Convert target to integers
y = y.astype(int)
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Normalize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Initialize and fit LDA
lda = LinearDiscriminantAnalysis(n_components=9) # 9 components for 10 classes
try:
lda.fit(X_train, y_train)
except Exception as e:
print(f&quot;Error fitting LDA: {e}&quot;)
raise
# Transform the data
X_train_lda = lda.transform(X_train)

X_test_lda = lda.transform(X_test)
# Train a classifier on the LDA-transformed data
classifier = LogisticRegression(max_iter=1000)
try:
classifier.fit(X_train_lda, y_train)
except Exception as e:
print(f&quot;Error fitting Logistic Regression: {e}&quot;)
raise
# Make predictions
y_pred = classifier.predict(X_test_lda)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f&quot;Accuracy: {accuracy:.2f}&quot;)
# Compute confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
# Convert confusion matrix to DataFrame for better visualization
conf_matrix_df = pd.DataFrame(conf_matrix, index=range(10), columns=range(10))
# Plot confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix_df, annot=True, fmt=&#39;d&#39;, cmap=&#39;Blues&#39;, cbar=False)
plt.title(&#39;Confusion Matrix&#39;)
plt.xlabel(&#39;Predicted Label&#39;)
plt.ylabel(&#39;True Label&#39;)
plt.show()
# Function to plot images
def plot_images(images, labels, predictions, n=10):
plt.figure(figsize=(10, 4))
for i in range(n):
plt.subplot(1, n, i + 1)
plt.imshow(images[i].reshape(28, 28), cmap=&#39;gray&#39;)
plt.title(f&#39;True: {labels[i]}\nPred: {predictions[i]}&#39;)
plt.axis(&#39;off&#39;)
plt.show()
# Plot some sample images from the test set
plot_images(X_test[:10], y_test[:10], y_pred[:10])