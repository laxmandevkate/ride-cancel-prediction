import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("ride.csv")

# ==========================================
# USE ONLY 2000 ROWS
# ==========================================

df = df.head(2000)

# ==========================================
# REMOVE EXTRA SPACES
# ==========================================

df.columns = df.columns.str.strip()

# ==========================================
# KEEP IMPORTANT COLUMNS
# ==========================================

df = df[[

    "Vehicle_Type",

    "Booking_Value",

    "Ride_Distance",

    "Driver_Ratings",

    "Customer_Rating",

    "Payment_Method",

    "Booking_Status"
]]

# ==========================================
# HANDLE NULL VALUES
# ==========================================

for col in df.columns:

    df[col] = df[col].fillna("Unknown")

# ==========================================
# CONVERT TARGET COLUMN
# ==========================================

df["Booking_Status"] = df[
    "Booking_Status"
].astype(str)

df["Booking_Status"] = df[
    "Booking_Status"
].apply(

    lambda x: 1

    if "cancel" in x.lower()

    else 0
)

# ==========================================
# CONVERT CATEGORICAL COLUMNS TO STRING
# ==========================================

categorical_columns = [

    "Vehicle_Type",

    "Payment_Method"
]

for col in categorical_columns:

    df[col] = df[col].astype(str)

# ==========================================
# LABEL ENCODING
# ==========================================

encoders = {}

for col in categorical_columns:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col]
    )

    encoders[col] = le

# ==========================================
# CONVERT NUMERIC COLUMNS
# ==========================================

numeric_columns = [

    "Booking_Value",

    "Ride_Distance",

    "Driver_Ratings",

    "Customer_Rating"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(

        df[col],

        errors="coerce"
    )

    df[col] = df[col].fillna(0)

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop(

    "Booking_Status",

    axis=1
)

y = df["Booking_Status"]

# ==========================================
# CHECK DATA
# ==========================================

print(df.head())

print(df.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42
)

# ==========================================
# RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)

# ==========================================
# TRAIN MODEL
# ==========================================

model.fit(

    X_train,

    y_train
)

# ==========================================
# PREDICTIONS
# ==========================================

predictions = model.predict(
    X_test
)

# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(

    y_test,

    predictions
)

print(

    "Accuracy:",

    accuracy
)

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(

    model,

    open(
        "model.pkl",
        "wb"
    )
)

pickle.dump(

    encoders,

    open(
        "encoders.pkl",
        "wb"
    )
)

print(

    "Model trained successfully"
)
