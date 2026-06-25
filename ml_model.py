import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import numpy as np

print("Generating dummy ML model and comprehensive disease data...")

# --- Dummy Data Generation ---
# In a real scenario, you'd load your actual, much larger dataset here.
# This dataset maps a few symptoms to a few dummy diseases.
data = {
    'symptoms': [
        ['fever', 'cough', 'sore_throat', 'runny_nose'],
        ['fever', 'headache', 'body_ache', 'fatigue', 'chills'],
        ['cough', 'runny_nose', 'sore_throat', 'sneezing'],
        ['fatigue', 'headache', 'muscle_weakness'],
        ['fever', 'fatigue', 'headache', 'nausea', 'light_sensitivity'],
        ['stomach_pain', 'nausea', 'vomiting', 'diarrhea', 'abdominal_cramps'],
        ['dizziness', 'headache', 'blurred_vision', 'neck_stiffness'],
        ['fever', 'cough', 'body_ache', 'fatigue', 'chills'],
        ['sore_throat', 'headache', 'swollen_glands'],
        ['fatigue', 'muscle_weakness', 'joint_pain'],
        ['fever', 'chills', 'cough', 'chest_pain', 'shortness_of_breath'],
        ['abdominal_pain', 'diarrhea', 'nausea'],
        ['chest_pain', 'shortness_of_breath', 'dizziness', 'sweating'],
        ['joint_pain', 'swelling', 'stiffness', 'redness'],
        ['skin_rash', 'itching', 'hives', 'swelling_face'],
        ['fever', 'headache', 'fatigue', 'sore_throat'],
        ['cough', 'sore_throat', 'hoarseness', 'difficulty_swallowing'],
        ['nausea', 'vomiting', 'dizziness', 'weakness'],
        ['headache', 'light_sensitivity', 'sound_sensitivity', 'numbness_tingling'],
        ['fever', 'body_ache', 'chills', 'cough', 'fatigue']
    ],
    'disease': [
        'Common Cold',
        'Influenza',
        'Common Cold',
        'Chronic Fatigue Syndrome',
        'Migraine',
        'Gastroenteritis',
        'Meningitis (Severe)', # Marked as severe
        'Influenza',
        'Strep Throat',
        'Chronic Fatigue Syndrome',
        'Pneumonia (Moderate)', # Marked as moderate
        'Gastroenteritis',
        'Myocardial Infarction (Severe)', # Marked as severe
        'Arthritis',
        'Allergic Reaction',
        'Influenza',
        'Strep Throat',
        'Gastroenteritis',
        'Migraine',
        'Influenza'
    ]
}

df = pd.DataFrame(data)

# Get all unique symptoms to create our feature set
all_symptoms = sorted(list(set(s for sublist in df['symptoms'] for s in sublist)))

# Create a MultiLabelBinarizer for symptoms
mlb = MultiLabelBinarizer()
symptom_features = mlb.fit_transform(df['symptoms'])
X = pd.DataFrame(symptom_features, columns=mlb.classes_)

y = df['disease']

# --- Train/Test Split (Optional for this tiny dataset, but good practice) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train Model ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Comprehensive Disease Information ---
# This is crucial for dynamic descriptions and recommendations
disease_info = {
    'Common Cold': {
        'severity': 'Mild',
        'description': 'A viral infection of your nose and throat. It\'s generally harmless, though it might not feel that way.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Get plenty of rest, drink fluids (water, juice, clear broth), use saline nasal sprays, gargle with salt water.',
                'Medication: Over-the-counter pain relievers (acetaminophen, ibuprofen) for fever/aches, decongestants, cough syrup.',
                'Activity: Avoid strenuous activities. Light walking is generally fine.'
            ],
            'Moderate': [], # Not typically moderate
            'Severe': [] # Not typically severe
        }
    },
    'Influenza': { # Often referred to as Flu
        'severity': 'Moderate',
        'description': 'A contagious respiratory illness caused by influenza viruses that infect the nose, throat, and sometimes the lungs.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Rest, drink plenty of fluids, use humidifiers, avoid contact with others.',
                'Medication: Antivirals (if prescribed by a doctor), OTC pain/fever reducers.'
            ],
            'Moderate': [
                'Consult a General Physician: A doctor can confirm diagnosis, prescribe antivirals if suitable, and monitor for complications.',
                'Activity: Avoid work/school to prevent spread and allow full recovery. Get adequate rest.'
            ],
            'Severe': [
                'Emergency Alert: If experiencing difficulty breathing, chest pain, sudden dizziness, severe vomiting, or confusion, seek immediate medical attention.'
            ]
        }
    },
    'Strep Throat': {
        'severity': 'Moderate',
        'description': 'A bacterial infection that can make your throat feel sore and scratchy.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Gargle with salt water, drink warm liquids, rest.'
            ],
            'Moderate': [
                'Consult a General Physician: Antibiotics are typically required to treat strep throat and prevent complications. Complete the full course of antibiotics.',
                'Activity: Rest is important. Avoid close contact with others to prevent spreading the infection.'
            ],
            'Severe': [
                'Seek urgent care if symptoms worsen drastically or if you develop severe difficulty swallowing/breathing.'
            ]
        }
    },
    'Chronic Fatigue Syndrome': {
        'severity': 'Moderate',
        'description': 'A complex illness characterized by extreme fatigue that lasts for at least six months and cannot be explained by an underlying medical condition.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Pacing activities to manage energy, gentle stretching.',
                'Activity: Regular, mild exercise (e.g., gentle walking, yoga) can be beneficial, but avoid overexertion.'
            ],
            'Moderate': [
                'Consult a General Physician/Specialist: A doctor can help manage symptoms, refer to specialists (e.g., sleep specialist, pain management), and discuss medication options for specific symptoms (e.g., sleep, pain).',
                'Activity: Graded exercise therapy (GET) or energy management techniques are often recommended under medical supervision.'
            ],
            'Severe': [
                'Regular medical follow-ups are crucial for severe cases to manage symptoms and complications.'
            ]
        }
    },
    'Migraine': {
        'severity': 'Moderate',
        'description': 'A severe headache accompanied by other symptoms, such as throbbing pain, sensitivity to light/sound, and nausea.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Rest in a dark, quiet room, apply a cold compress to the forehead.'
            ],
            'Moderate': [
                'Consult a General Physician: A doctor can diagnose migraines, recommend or prescribe abortive medications (e.g., triptans) and preventive treatments, and help identify triggers.'
            ],
            'Severe': [
                'Emergency Alert: If it\'s the "worst headache of your life," or accompanied by stiff neck, fever, paralysis, or confusion, seek immediate medical attention as it could be a sign of a more serious condition.'
            ]
        }
    },
    'Gastroenteritis': { # Stomach Flu
        'severity': 'Moderate',
        'description': 'An inflammation of the stomach and intestines, typically caused by viral or bacterial infection, leading to vomiting or diarrhea.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Drink plenty of clear fluids (water, broth, oral rehydration solutions), eat bland foods (BRAT diet: bananas, rice, applesauce, toast), rest.',
                'Medication: Over-the-counter anti-diarrheal or anti-nausea medications if approved by a doctor.'
            ],
            'Moderate': [
                'Consult a General Physician: A doctor can assess hydration levels, rule out more serious infections, and recommend specific treatments, especially for young children, elderly, or those with compromised immune systems.'
            ],
            'Severe': [
                'Emergency Alert: Seek immediate medical attention if you show signs of severe dehydration (e.g., extreme thirst, reduced urination, sunken eyes, lethargy), high fever, bloody or black stools, or severe abdominal pain.'
            ]
        }
    },
    'Meningitis (Severe)': {
        'severity': 'Severe',
        'description': 'An inflammation of the membranes surrounding the brain and spinal cord, often life-threatening.',
        'recommendations': {
            'Severe': [
                '**Emergency Alert:** This is a medical emergency. Seek immediate hospital care. Do NOT delay.',
                '**Nearest Hospital:** Use the hospital locator immediately.'
            ]
        }
    },
    'Pneumonia (Moderate)': {
        'severity': 'Moderate',
        'description': 'An infection that inflames air sacs in one or both lungs, which may fill with fluid or pus.',
        'recommendations': {
            'Mild': [], # Not typically mild
            'Moderate': [
                'Consult a General Physician: Pneumonia often requires antibiotics or antivirals, prescribed by a doctor. Follow treatment plan closely.',
                'Home Remedies: Rest, drink plenty of fluids, use humidifiers, avoid smoking.',
                'Activity: Avoid strenuous activity. Gradually increase activity as symptoms improve.'
            ],
            'Severe': [
                'Emergency Alert: If experiencing severe shortness of breath, chest pain, high fever, or confusion, seek immediate hospital care.'
            ]
        }
    },
    'Myocardial Infarction (Severe)': { # Heart Attack
        'severity': 'Severe',
        'description': 'Occurs when blood flow to the heart muscle is abruptly cut off, causing tissue damage.',
        'recommendations': {
            'Severe': [
                '**Emergency Alert:** This is a life-threatening medical emergency. Call emergency services immediately and proceed to the nearest hospital. Do NOT drive yourself.',
                '**Nearest Hospital:** Use the hospital locator immediately.'
            ]
        }
    },
    'Arthritis': {
        'severity': 'Moderate',
        'description': 'Inflammation of one or more joints, causing pain and stiffness.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Heat/cold therapy, gentle joint exercises, topical pain relief creams.'
            ],
            'Moderate': [
                'Consult a General Physician/Rheumatologist: A doctor can diagnose the type of arthritis, recommend physical therapy, pain management strategies, and prescribe medications (e.g., NSAIDs, DMARDs).',
                'Activity: Regular, low-impact exercise (swimming, cycling) can help maintain joint flexibility and strengthen surrounding muscles. Consult a physical therapist.'
            ],
            'Severe': [
                'Regular medical follow-ups are crucial to manage disease progression and prevent severe joint damage.'
            ]
        }
    },
    'Allergic Reaction': {
        'severity': 'Mild', # Can be severe, but starting mild for example
        'description': 'The immune system\'s response to a substance that\'s not harmful to most people.',
        'recommendations': {
            'Mild': [
                'Home Remedies: Identify and avoid the allergen. Antihistamines (OTC) can help with itching and rash.',
                'Medication: Over-the-counter antihistamines. Topical corticosteroids for skin rashes.'
            ],
            'Moderate': [
                'Consult a General Physician: If symptoms persist or worsen, a doctor can help identify allergens and prescribe stronger medications.'
            ],
            'Severe': [
                'Emergency Alert: If experiencing difficulty breathing, swelling of the face/throat, dizziness, or rapid pulse (anaphylaxis), seek immediate emergency medical care.'
            ]
        }
    }
}

# --- Save Model, Binarizer, and Disease Info ---
joblib.dump(model, 'disease_model.pkl')
joblib.dump(mlb, 'symptom_binarizer.pkl')
joblib.dump(disease_info, 'disease_info.pkl') # Save the comprehensive info

print("Dummy ML model (disease_model.pkl), symptom binarizer (symptom_binarizer.pkl), and comprehensive disease information (disease_info.pkl) saved successfully.")
print(f"Known symptoms for the model: {all_symptoms}")