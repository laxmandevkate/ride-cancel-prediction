from flask import Flask
from flask import render_template
from flask import request
from flask import jsonify

import pandas as pd
import pickle
import os

# ==========================================
# CREATE FLASK APP
# ==========================================

app = Flask(__name__)

# ==========================================
# TRAIN MODEL IF NOT EXISTS
# ==========================================

if not os.path.exists("model.pkl"):

    import train

# ==========================================
# LOAD MODEL & ENCODERS
# ==========================================

model = pickle.load(
    open("model.pkl", "rb")
)

encoders = pickle.load(
    open("encoders.pkl", "rb")
)

# ==========================================
# HOME ROUTE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )

# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    try:

        data = request.json

        # ==========================================
        # GET VALUES
        # ==========================================

        vehicle_type = str(
            data["Vehicle_Type"]
        )

        booking_value = float(
            data["Booking_Value"]
        )

        ride_distance = float(
            data["Ride_Distance"]
        )

        driver_rating = float(
            data["Driver_Ratings"]
        )

        customer_rating = float(
            data["Customer_Rating"]
        )

        payment_method = str(
            data["Payment_Method"]
        )

        # ==========================================
        # HANDLE UNKNOWN VALUES
        # ==========================================

        if vehicle_type not in encoders[
            "Vehicle_Type"
        ].classes_:

            vehicle_type = encoders[
                "Vehicle_Type"
            ].classes_[0]

        if payment_method not in encoders[
            "Payment_Method"
        ].classes_:

            payment_method = encoders[
                "Payment_Method"
            ].classes_[0]

        # ==========================================
        # ENCODE VALUES
        # ==========================================

        vehicle_type = encoders[
            "Vehicle_Type"
        ].transform([
            vehicle_type
        ])[0]

        payment_method = encoders[
            "Payment_Method"
        ].transform([
            payment_method
        ])[0]

        # ==========================================
        # CREATE DATAFRAME
        # ==========================================

        input_data = pd.DataFrame([[
            
            vehicle_type,

            booking_value,

            ride_distance,

            driver_rating,

            customer_rating,

            payment_method

        ]], columns=[

            "Vehicle_Type",

            "Booking_Value",

            "Ride_Distance",

            "Driver_Ratings",

            "Customer_Rating",

            "Payment_Method"
        ])

        # ==========================================
        # PREDICT
        # ==========================================

        prediction = model.predict(
            input_data
        )[0]

        probability = model.predict_proba(
            input_data
        )[0][1] * 100

        # ==========================================
        # RESULT
        # ==========================================

        if prediction == 1:

            result = (
                "Ride likely to be Cancelled"
            )

        else:

            result = (
                "Ride likely to Complete"
            )

        return jsonify({

            "prediction": result,

            "probability": round(
                probability,
                2
            )

        })

    except Exception as e:

        print(e)

        return jsonify({

            "prediction": "Error",

            "probability": 0
        })

# ==========================================
# RUN APP
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True
    )
