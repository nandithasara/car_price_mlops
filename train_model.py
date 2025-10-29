import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# -------------------------------------
# ✅ Load dataset
# -------------------------------------
df = pd.read_csv("car_data.csv")

# Select relevant columns
X = df[['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']]
y = df['Selling_Price']

# -------------------------------------
# ✅ Define preprocessing for categorical columns
# -------------------------------------
categorical_features = ['Fuel_Type', 'Seller_Type', 'Transmission']
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# -------------------------------------
# ✅ Build full pipeline (encoding + regression)
# -------------------------------------
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# -------------------------------------
# ✅ Split and train
# -------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)

# -------------------------------------
# ✅ Evaluate model
# -------------------------------------
r2_score = model.score(X_test, y_test)
print(f"✅ Model trained successfully! R² Score: {r2_score:.4f}")

# -------------------------------------
# ✅ Save model
# -------------------------------------
joblib.dump(model, "car_price_model.pkl")
print("💾 Model saved as car_price_model.pkl")








