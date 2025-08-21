import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import torch
from torchvision import transforms
from classification_model import SimpleCNN  
from PIL import Image

# Initialize the Flask app
app = Flask(__name__)

# Load model and classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN()  # Load the SimpleCNN model
model.load_state_dict(torch.load('model.pth'))  # Path to your trained model
model.to(device)
model.eval()

# Image upload settings
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Image transformations for preprocessing
transform = transforms.Compose([
    transforms.Resize((64, 64)),  # Resize image to match model input size
    transforms.Grayscale(),  # Convert to grayscale if needed
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229]),  # Adjusted for single channel
])

# Allowed file types for uploads
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Route for home page
@app.route('/')
def index():
    return render_template('index.html')

# Route to handle image upload and prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Open the image file and apply transformation
        img = Image.open(filepath)
        img = transform(img).unsqueeze(0).to(device)

        # Prediction
        with torch.no_grad():
            output = model(img)
            _, preds = torch.max(output, 1)

        # Get the predicted class
        predicted_class = preds.item()

        return jsonify({'class': predicted_class, 'filename': filename})

    return jsonify({'error': 'Invalid file type'})

if __name__ == "__main__":
    app.run(debug=True)




