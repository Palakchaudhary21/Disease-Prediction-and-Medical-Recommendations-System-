from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import re # For NLP-like symptom extraction

app = Flask(__name__)

# --- Load ML Model, Binarizer, and Disease Info ---
try:
    model = joblib.load('disease_model.pkl')
    symptom_binarizer = joblib.load('symptom_binarizer.pkl')
    disease_info = joblib.load('disease_info.pkl')
    print("ML model, binarizer, and disease info loaded successfully.")
except FileNotFoundError:
    print("Error: Model files not found. Please run ml_model.py first to generate them.")
    exit() # Exit if models are not available

# Get all known symptoms from the binarizer for the frontend
KNOWN_SYMPTOMS = sorted([s.replace('_', ' ').title() for s in symptom_binarizer.classes_]) # For display
RAW_KNOWN_SYMPTOMS = symptom_binarizer.classes_ # For model input matching

# --- Utility Function to Process Symptoms ---
def process_symptoms_for_model(symptoms_list):
    # Create a DataFrame for prediction with all known symptoms
    input_df = pd.DataFrame(0, index=[0], columns=RAW_KNOWN_SYMPTOMS)
    
    # Set 1 for present symptoms
    for symptom in symptoms_list:
        # Match raw symptom names from the binarizer
        if symptom in RAW_KNOWN_SYMPTOMS:
            input_df[symptom] = 1
    return input_df

# --- Route for Home Page ---
@app.route('/')
def index():
    # Pass the sorted list of known symptoms to the template
    return render_template('index.html', known_symptoms=KNOWN_SYMPTOMS)

# --- Route for Prediction ---
@app.route('/predict', methods=['POST'])
def predict():
    user_symptoms_text = request.form.get('symptoms_text', '').lower()
    selected_symptoms_form = request.form.getlist('symptom_checkbox')

    all_user_symptoms_raw = set()

    # Process text input (very basic NLP for demonstration)
    if user_symptoms_text:
        # Simple tokenization and matching against raw symptom names
        for known_symptom_raw in RAW_KNOWN_SYMPTOMS:
            # Replace underscores with spaces for matching, then check word boundaries
            if re.search(r'\b' + re.escape(known_symptom_raw.replace('_', ' ')) + r'\b', user_symptoms_text):
                all_user_symptoms_raw.add(known_symptom_raw)

    # Add symptoms from checkboxes (values are already raw symptom names from template)
    for symptom_display_name in selected_symptoms_form:
        # Convert back to raw format if needed (e.g., "Sore Throat" -> "sore_throat")
        raw_symptom = symptom_display_name.lower().replace(' ', '_')
        if raw_symptom in RAW_KNOWN_SYMPTOMS:
             all_user_symptoms_raw.add(raw_symptom)
    
    if not all_user_symptoms_raw:
        return jsonify({
            'error': 'Please enter or select at least one symptom.',
            'recommendations': ['Consider consulting a doctor for any health concerns.']
        })

    # Prepare input for the model
    input_for_model = process_symptoms_for_model(list(all_user_symptoms_raw))

    # Get predictions (probabilities)
    probabilities = model.predict_proba(input_for_model)[0]
    
    # Get top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3] # Sort descending, get top 3 indices
    top_predictions_data = []
    has_severe = False

    for i in top_indices:
        disease_name = model.classes_[i]
        confidence = probabilities[i] * 100
        
        info = disease_info.get(disease_name, {
            'severity': 'Unknown',
            'description': 'No detailed description available.',
            'recommendations': {'Mild': ['Seek medical advice.']}
        })
        
        severity = info['severity']
        
        # Determine the most relevant recommendations based on the predicted severity
        current_recommendations = info['recommendations'].get(severity, info['recommendations'].get('Mild', []))
        
        if severity == 'Severe':
            has_severe = True

        top_predictions_data.append({
            'disease': disease_name,
            'confidence': f"{confidence:.2f}%",
            'severity': severity,
            'description': info['description'],
            'recommendations_list': current_recommendations # Use a list for multiple recommendations
        })

    # General recommendations based on highest severity in top predictions
    # This part can be refined further if you want more holistic general advice.
    overall_recommendations = []
    if has_severe:
        overall_recommendations.append("**Emergency Alert:** Your symptoms might indicate a severe condition. Seek immediate medical attention and utilize the nearest hospital locator.")
    elif any(p['severity'] == 'Moderate' for p in top_predictions_data):
        overall_recommendations.append("For moderate conditions, it is recommended to consult a general physician for proper diagnosis and treatment.")
    else: # If all are mild or unknown
        overall_recommendations.append("For mild conditions, consider home remedies and rest. If symptoms persist or worsen, please consult a healthcare professional.")

    return jsonify({
        'predictions': top_predictions_data,
        'overall_recommendations': overall_recommendations,
        'has_severe_condition': has_severe
    })

# --- Placeholder for Hospital Locator ---
# This would typically involve client-side JavaScript using Google Maps API.
# You might have a backend endpoint to proxy requests or handle API key securely.
@app.route('/get_hospitals', methods=['GET'])
def get_hospitals():
    # In a real application, you'd integrate with Google Maps Places API here
    # Example (simplified, client-side would handle actual map display):
    # latitude = request.args.get('lat')
    # longitude = request.args.get('lon')
    # Use these coords to query Google Maps API for nearby hospitals.
    
    dummy_hospitals = [
        {"name": "City General Hospital", "address": "123 Main St, Anytown", "distance": "2.5 km", "lat": 34.0522, "lon": -118.2437},
        {"name": "Community Health Center", "address": "456 Oak Ave, Anytown", "distance": "4.1 km", "lat": 34.0600, "lon": -118.2500},
        {"name": "Urgent Care Clinic", "address": "789 Pine Ln, Anytown", "distance": "1.8 km", "lat": 34.0450, "lon": -118.2350}
    ]
    return jsonify({"hospitals": dummy_hospitals})


if __name__ == '__main__':
    app.run(debug=True)