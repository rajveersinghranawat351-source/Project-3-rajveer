import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import base64
from io import BytesIO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp'}

# Disease classes as per the project specification
DISEASE_CLASSES = [
    'Acne and Rosacea',
    'Actinic Keratosis Basal Cell Carcinoma',
    'Atopic Dermatitis',
    'Bullous Disease',
    'Cellulitis Impetigo',
    'Eczema',
    'Exanthems and Drug Eruptions',
    'Hair Loss Alopecia',
    'Herpes HPV and STDs',
    'Light Diseases and Disorders of Pigmentation',
    'Lupus and other Connective Tissue diseases',
    'Melanoma Skin Cancer Nevi and Moles',
    'Nail Fungus and other Nail Disease',
    'Poison Ivy and other Contact Dermatitis',
    'Psoriasis and Lichen Planus',
    'Scabies Lyme Disease and other Infestations',
    'Seborrheic Keratoses and other Benign Tumors',
    'Systemic Disease',
    'Tinea Ringworm Candidiasis',
    'Urticaria Hives',
    'Vascular Tumors',
    'Vasculitis Photos',
    'Warts Molluscum and other Viral Infections'
]

DISEASE_INFO = {
    'Acne and Rosacea': {
        'description': 'Inflammatory skin conditions affecting hair follicles and sebaceous glands.',
        'symptoms': ['Red bumps', 'Pimples', 'Blackheads', 'Facial redness', 'Visible blood vessels'],
        'severity': 'Mild to Moderate',
        'treatment': 'Topical retinoids, antibiotics, benzoyl peroxide, laser therapy for rosacea.',
        'color': '#FF6B6B'
    },
    'Actinic Keratosis Basal Cell Carcinoma': {
        'description': 'Pre-cancerous and cancerous skin lesions caused by UV damage.',
        'symptoms': ['Rough scaly patches', 'Flat lesions', 'Pearly bumps', 'Non-healing sores'],
        'severity': 'High – Consult dermatologist immediately',
        'treatment': 'Cryotherapy, excision, Mohs surgery, radiation therapy.',
        'color': '#FF4444'
    },
    'Atopic Dermatitis': {
        'description': 'Chronic inflammatory skin condition causing itchy, inflamed skin.',
        'symptoms': ['Intense itching', 'Red rashes', 'Dry skin', 'Skin thickening', 'Small raised bumps'],
        'severity': 'Mild to Severe',
        'treatment': 'Moisturizers, topical corticosteroids, immunosuppressants, biologics.',
        'color': '#FFA500'
    },
    'Bullous Disease': {
        'description': 'Group of disorders causing fluid-filled blisters on skin and mucous membranes.',
        'symptoms': ['Large fluid-filled blisters', 'Skin fragility', 'Itching', 'Pain'],
        'severity': 'Moderate to Severe',
        'treatment': 'Corticosteroids, immunosuppressants, antibiotics.',
        'color': '#FF8C00'
    },
    'Cellulitis Impetigo': {
        'description': 'Bacterial skin infections affecting different skin layers.',
        'symptoms': ['Redness and swelling', 'Warmth', 'Honey-colored crusts', 'Blisters'],
        'severity': 'Moderate – Seek medical attention',
        'treatment': 'Topical or oral antibiotics depending on severity.',
        'color': '#DC143C'
    },
    'Eczema': {
        'description': 'Inflammatory skin condition causing itchy, dry, and cracked skin.',
        'symptoms': ['Itching', 'Dry patches', 'Redness', 'Skin scaling', 'Oozing'],
        'severity': 'Mild to Moderate',
        'treatment': 'Emollients, topical steroids, antihistamines, avoiding triggers.',
        'color': '#FFA07A'
    },
    'Exanthems and Drug Eruptions': {
        'description': 'Skin rashes caused by viral infections or drug reactions.',
        'symptoms': ['Widespread rash', 'Fever', 'Itching', 'Skin peeling'],
        'severity': 'Variable – May require urgent care',
        'treatment': 'Stopping causative drug, antihistamines, corticosteroids.',
        'color': '#FF7F50'
    },
    'Hair Loss Alopecia': {
        'description': 'Conditions causing partial or total hair loss.',
        'symptoms': ['Patchy hair loss', 'Thinning hair', 'Scalp irritation', 'Receding hairline'],
        'severity': 'Low to Moderate',
        'treatment': 'Minoxidil, finasteride, immunotherapy, hair transplant.',
        'color': '#CD853F'
    },
    'Herpes HPV and STDs': {
        'description': 'Viral infections transmitted through skin contact or sexual contact.',
        'symptoms': ['Sores or ulcers', 'Blisters', 'Warts', 'Rashes', 'Itching'],
        'severity': 'Moderate – Medical consultation required',
        'treatment': 'Antiviral medications, topical treatments, vaccination (HPV).',
        'color': '#8B0000'
    },
    'Light Diseases and Disorders of Pigmentation': {
        'description': 'Conditions affecting skin color and pigmentation.',
        'symptoms': ['Uneven skin tone', 'White patches', 'Dark spots', 'Hyperpigmentation'],
        'severity': 'Low to Moderate',
        'treatment': 'Sun protection, topical bleaching agents, laser therapy.',
        'color': '#DEB887'
    },
    'Lupus and other Connective Tissue diseases': {
        'description': 'Autoimmune diseases that can affect skin and other organs.',
        'symptoms': ['Butterfly rash', 'Photosensitivity', 'Discoid lesions', 'Joint pain'],
        'severity': 'Moderate to Severe – Specialist required',
        'treatment': 'Antimalarials, corticosteroids, immunosuppressants.',
        'color': '#9400D3'
    },
    'Melanoma Skin Cancer Nevi and Moles': {
        'description': 'Pigmented lesions ranging from benign moles to malignant melanoma.',
        'symptoms': ['Asymmetric moles', 'Irregular borders', 'Multiple colors', 'Large diameter'],
        'severity': 'Critical – Immediate dermatologist consultation',
        'treatment': 'Surgical excision, immunotherapy, targeted therapy, radiation.',
        'color': '#000080'
    },
    'Nail Fungus and other Nail Disease': {
        'description': 'Infections and disorders affecting fingernails and toenails.',
        'symptoms': ['Thickened nails', 'Yellow discoloration', 'Brittle nails', 'Nail separation'],
        'severity': 'Low to Moderate',
        'treatment': 'Antifungal medications, topical treatments, nail removal in severe cases.',
        'color': '#8B8682'
    },
    'Poison Ivy and other Contact Dermatitis': {
        'description': 'Skin reactions from contact with irritants or allergens.',
        'symptoms': ['Itchy rash', 'Blisters', 'Redness', 'Swelling', 'Burning sensation'],
        'severity': 'Mild to Moderate',
        'treatment': 'Avoiding triggers, topical corticosteroids, antihistamines, cold compresses.',
        'color': '#228B22'
    },
    'Psoriasis and Lichen Planus': {
        'description': 'Chronic inflammatory conditions causing scaly skin plaques.',
        'symptoms': ['Scaly plaques', 'Silvery scales', 'Itching', 'Nail changes', 'Joint pain'],
        'severity': 'Moderate to Severe',
        'treatment': 'Topical steroids, phototherapy, biologics, systemic medications.',
        'color': '#4682B4'
    },
    'Scabies Lyme Disease and other Infestations': {
        'description': 'Parasitic infestations affecting the skin.',
        'symptoms': ['Intense nighttime itching', 'Burrow tracks', 'Rash', 'Bulls-eye rash (Lyme)'],
        'severity': 'Moderate – Treatment required',
        'treatment': 'Permethrin cream, oral ivermectin, antibiotics for Lyme disease.',
        'color': '#8B4513'
    },
    'Seborrheic Keratoses and other Benign Tumors': {
        'description': 'Non-cancerous skin growths that commonly appear with aging.',
        'symptoms': ['Waxy brown growths', 'Stuck-on appearance', 'Variable size', 'Rough texture'],
        'severity': 'Low – Benign condition',
        'treatment': 'Usually no treatment needed; cryotherapy or laser if cosmetically bothersome.',
        'color': '#6B8E23'
    },
    'Systemic Disease': {
        'description': 'Skin manifestations of internal systemic diseases.',
        'symptoms': ['Various skin changes', 'Associated systemic symptoms', 'Recurring rashes'],
        'severity': 'Variable – Medical evaluation essential',
        'treatment': 'Treatment of underlying systemic condition.',
        'color': '#708090'
    },
    'Tinea Ringworm Candidiasis': {
        'description': 'Fungal infections of the skin caused by dermatophytes or Candida.',
        'symptoms': ['Ring-shaped rash', 'Scaling', 'Itching', 'Red borders', 'Skin cracking'],
        'severity': 'Mild to Moderate',
        'treatment': 'Topical or oral antifungal medications.',
        'color': '#FF6347'
    },
    'Urticaria Hives': {
        'description': 'Allergic reaction causing raised, itchy welts on the skin.',
        'symptoms': ['Raised welts', 'Intense itching', 'Swelling', 'Red or skin-colored bumps'],
        'severity': 'Mild (severe if anaphylaxis)',
        'treatment': 'Antihistamines, avoiding triggers, epinephrine for severe reactions.',
        'color': '#FF69B4'
    },
    'Vascular Tumors': {
        'description': 'Tumors arising from blood or lymph vessels in the skin.',
        'symptoms': ['Red or purple growths', 'Soft masses', 'Bleeding', 'Skin discoloration'],
        'severity': 'Variable – Medical evaluation needed',
        'treatment': 'Observation, laser therapy, surgical removal, medications.',
        'color': '#C71585'
    },
    'Vasculitis Photos': {
        'description': 'Inflammation of blood vessels affecting the skin.',
        'symptoms': ['Purple spots', 'Skin ulcers', 'Raised bumps', 'Livedo reticularis'],
        'severity': 'Moderate to Severe',
        'treatment': 'Corticosteroids, immunosuppressants, treatment of underlying cause.',
        'color': '#800080'
    },
    'Warts Molluscum and other Viral Infections': {
        'description': 'Viral infections causing skin growths and lesions.',
        'symptoms': ['Rough growths', 'Dome-shaped bumps', 'Skin-colored lesions', 'Clusters'],
        'severity': 'Low to Mild',
        'treatment': 'Salicylic acid, cryotherapy, laser treatment, topical immunotherapy.',
        'color': '#20B2AA'
    }
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image_path):
    """Preprocess image for model input"""
    try:
        from PIL import Image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {str(e)}")

def load_model():
    """Load the trained model"""
    try:
        import tensorflow as tf
        model_path = 'model/skin_disease_model.h5'
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            return model
        return None
    except Exception:
        return None

def predict_disease(image_path):
    """Make prediction on the uploaded image"""
    model = load_model()

    if model is not None:
        # Use actual model
        img_array = preprocess_image(image_path)
        predictions = model.predict(img_array)[0]
        top_indices = np.argsort(predictions)[::-1][:3]
        results = []
        for idx in top_indices:
            results.append({
                'disease': DISEASE_CLASSES[idx],
                'confidence': float(predictions[idx]) * 100
            })
    else:
        # Demo mode: simulate predictions based on image analysis
        from PIL import Image
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)

        # Use image statistics to seed "prediction" for demo purposes
        mean_r = float(np.mean(img_array[:, :, 0]))
        mean_g = float(np.mean(img_array[:, :, 1]))
        mean_b = float(np.mean(img_array[:, :, 2]))

        np.random.seed(int((mean_r + mean_g + mean_b) * 10) % 2**31)
        rand_indices = np.random.choice(len(DISEASE_CLASSES), 3, replace=False)
        confidences = sorted(np.random.dirichlet(np.ones(3)) * 100, reverse=True)

        results = []
        for i, idx in enumerate(rand_indices):
            results.append({
                'disease': DISEASE_CLASSES[idx],
                'confidence': round(float(confidences[i]), 2)
            })

    # Add disease info
    for result in results:
        disease_name = result['disease']
        if disease_name in DISEASE_INFO:
            result.update(DISEASE_INFO[disease_name])
        else:
            result.update({
                'description': 'Skin condition detected. Please consult a dermatologist.',
                'symptoms': ['Various skin symptoms'],
                'severity': 'Consult a doctor',
                'treatment': 'Professional medical evaluation recommended.',
                'color': '#6B7280'
            })

    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, JPEG, or BMP'}), 400

    try:
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        results = predict_disease(filepath)

        # Clean up
        try:
            os.remove(filepath)
        except Exception:
            pass

        return jsonify({
            'success': True,
            'predictions': results,
            'model_status': 'demo' if load_model() is None else 'trained'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/diseases')
def diseases():
    return jsonify({'diseases': DISEASE_CLASSES, 'info': DISEASE_INFO})

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    os.makedirs('model', exist_ok=True)
    print("🔬 Skin Disease Detection System starting...")
    print(f"📊 Loaded {len(DISEASE_CLASSES)} disease categories")
    app.run(debug=True, host='0.0.0.0', port=5000)
