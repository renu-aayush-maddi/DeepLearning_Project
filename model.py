import torch
import torchvision.transforms as transforms
from PIL import Image
from classification_model import CNN


def load_model(model_path):
    model = CNN()  # No need to pass num_classes
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model



def predict(model, image, classes):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    if not isinstance(image, torch.Tensor):
        image = transform(image)

    image = image.unsqueeze(0)  # Add batch dimension

    if image.dim() == 5:  # Fix extra dimension issue
        image = image.squeeze(1)

    print("Image shape before model:", image.shape)  # Debugging

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

