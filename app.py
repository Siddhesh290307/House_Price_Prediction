import gradio as gr
import tensorflow as tf
import numpy as np

# Load your trained model
model = tf.keras.models.load_model("model2_ann.keras")

# USD to INR conversion rate
USD_TO_INR = 90.0

# Function to make predictions
def predict_price(square_feet, num_rooms, age, distance_to_city):
    # Prepare input as array
    x = np.array([[square_feet, num_rooms, age, distance_to_city]])
    
    # Model predicts in original units (USD)
    price_usd = model.predict(x, verbose=0)[0][0]
    
    # Clip negative predictions to 0
    price_usd = max(price_usd, 0)
    
    # Convert to INR
    price_inr = price_usd * USD_TO_INR
    
    # Round and return
    return f"₹{round(price_inr, 2)}"

# Gradio interface
iface = gr.Interface(
    fn=predict_price,
    inputs=[
        gr.Number(label="Square Feet"),
        gr.Number(label="Number of Rooms"),
        gr.Number(label="Age of Property"),
        gr.Number(label="Distance to City (km)")
    ],
    outputs=gr.Textbox(label="Predicted Price"),
    title="House Price Prediction",
    description="Predict house prices in INR (negative predictions are clipped to 0)."
)

# Launch the app
iface.launch()
