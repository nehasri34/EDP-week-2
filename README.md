# Week 2 – Linear Regression

# What I Learned This Week

This week, I started learning the basics of Machine Learning by working with **Linear Regression**. I learned the complete process of taking a dataset, preparing it, training a model, checking how well it performs, and finally using the model to make predictions.
For practice, I worked with a **Student Performance dataset** and built a **Multiple Linear Regression model** to predict the Performance Index.

---

## 1. Understanding Linear Regression

I learned what **Linear Regression** is and how it is used to predict a numerical value based on one or more input variables.

I understood the basic idea of finding a relationship between the input features and the target value. I also learned the difference between **Simple Linear Regression** and **Multiple Linear Regression**.

In my project, I used **Multiple Linear Regression** because I had more than one input feature.

## 2. Understanding Features and Target

I learned how to identify the **features (X)** and **target variable (y)** in a dataset.

For my Student Performance dataset, the features were:
- Hours Studied
- Previous Scores
- Extracurricular Activities
- Sleep Hours
- Sample Question Papers Practiced
The target variable was:
- Performance Index
I understood that the model uses the features as input and learns to predict the target.

## 3. Loading and Exploring the Dataset

I learned how to load a CSV dataset using **Pandas** and store it in a DataFrame.

I practiced using:

- `pd.read_csv()`
- `head()`
- `shape`
- `columns`
- `info()`
- `describe()`

## 4. Checking and Cleaning the Data

I learned why data needs to be checked before training a Machine Learning model.

I used:

- `isnull().sum()` to check for missing values
- `value_counts()` to understand categorical values
I also learned that Machine Learning models generally require numerical input.
My dataset contained an `Extracurricular Activities` column with `Yes` and `No` values, so I converted them into numerical values:
```text
Yes → 1
No  → 0
````
This helped me understand the importance of **data preprocessing** before giving data to a Machine Learning model.

## 5. Selecting X and y

I learned how to separate the dataset into **input features** and the **target variable**.

I created:

```python
X = df[
    [
        'Hours Studied',
        'Previous Scores',
        'Extracurricular Activities',
        'Sleep Hours',
        'Sample Question Papers Practiced'
    ]
]

y = df['Performance Index']
```
This helped me understand how a Machine Learning model receives input data and what it is expected to predict.

## 6. Train/Test Split

I learned why we should not train and test a model using the same data.

I used **`train_test_split()`** from Scikit-learn to divide the dataset into:
* **80% training data**
* **20% testing data**
The training data is used by the model to learn patterns, while the testing data is used to check how well the model performs on data it has not seen before.
I also learned about **`random_state`** and why setting it helps make the split reproducible.

Example:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

## 7. Creating and Training the Model

I learned how to create a **Linear Regression model** using Scikit-learn.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
```
I then trained the model using:

```python
model.fit(X_train, y_train)
```

## 8. Making Predictions

After training the model, I learned how to make predictions using:

```python
y_pred = model.predict(X_test)
```

I understood that **`predict()`** takes the test features and produces the values predicted by the trained model.

I also compared the **actual values** with the **predicted values** to see how close the predictions were.

Example:

```python
comparison = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_pred
})

comparison.head()
```

## 9. Understanding Model Coefficients

I learned how to look at the coefficients learned by the Linear Regression model using:

```python
model.coef_
```
I understood that the coefficients show the estimated relationship between each feature and the predicted target while keeping the other features constant.

I also learned about the model's **intercept** using:

```python
model.intercept_
```
The coefficients I obtained from my model were:

| Feature                          | Coefficient |
| -------------------------------- | ----------: |
| Hours Studied                    |    2.852484 |
| Previous Scores                  |    1.016988 |
| Extracurricular Activities       |    0.608617 |
| Sleep Hours                      |    0.476941 |
| Sample Question Papers Practiced |    0.191831 |


## 10. Model Evaluation

I learned that simply making predictions is not enough. We also need to measure how well the model performs.

I learned four important regression evaluation metrics.

### MAE – Mean Absolute Error

MAE tells me the average absolute difference between the actual and predicted values.

A lower MAE generally means the predictions are closer to the actual values.

```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, y_pred)

print("MAE:", mae)
```
### MSE – Mean Squared Error

MSE calculates the average of the squared prediction errors.

I learned that larger errors have a greater effect because the errors are squared.

```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, y_pred)

print("MSE:", mse)
```
### RMSE – Root Mean Squared Error

RMSE is the square root of MSE.

I learned that RMSE is easier to interpret because it is expressed in the **same units as the target variable**.

```python
import numpy as np

rmse = np.sqrt(mse)

print("RMSE:", rmse)
```
### R² Score

I learned that **R²** measures how much of the variation in the target variable is explained by the model.

A value closer to **1 generally indicates stronger explanatory performance**.

```python
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)

print("R² Score:", r2)
```
## 11. Actual vs Predicted Visualization

I learned how to use **Matplotlib** to visualize the relationship between actual and predicted values.

I created an **Actual vs Predicted Performance Index** scatter plot to visually understand how well the model's predictions matched the actual values.

```python
import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Performance Index")
plt.ylabel("Predicted Performance Index")
plt.title("Actual vs Predicted Performance Index")

plt.show()
```

This visualization helped me understand the performance of the regression model more intuitively.

## 12. Predicting New Data

Finally, I learned how to use the trained model to make a prediction for a completely new student.

For example, I provided the model with a new student's:

* Hours Studied = 8
* Previous Scores = 85
* Extracurricular Activities = Yes
* Sleep Hours = 7
* Sample Question Papers Practiced = 6

Since the model uses numerical values, `Yes` was represented as `1`.

```python
new_student = pd.DataFrame({
    'Hours Studied': [8],
    'Previous Scores': [85],
    'Extracurricular Activities': [1],
    'Sleep Hours': [7],
    'Sample Question Papers Practiced': [6]
})

prediction = model.predict(new_student)

print("Predicted Performance Index:", prediction[0])
```

The model predicted a **Performance Index of approximately 80.44** for this sample student.

This helped me understand how a trained Machine Learning model can be used to make predictions on **new and unseen data**.

## Key Takeaways

By completing this week's work, I learned the complete basic workflow of building a Machine Learning regression model:

```text
Dataset
   ↓
Load Data
   ↓
Explore Data
   ↓
Clean & Preprocess Data
   ↓
Select Features and Target
   ↓
Train/Test Split
   ↓
Create Linear Regression Model
   ↓
Train Model
   ↓
Make Predictions
   ↓
Evaluate Model
   ↓
Visualize Results
   ↓
Predict New Data
```
