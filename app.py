import gradio as gr
import torch
from PIL import Image
from model import GestureCNN
from dataset import get_transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GestureCNN(num_classes=10)

classes = [
    "Palm", "L", "Fist", "Fist Moved", 
    "Thumb", "Index", "Ok", "Palm Moved", 
    "C", "Down"
]

import os

def load_model_weights():
    try:
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pth")
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
        return True
    except FileNotFoundError:
        print(f"Model file '{model_path}' not found. Please train the model first.")
        return False

transform = get_transforms()

def predict_gesture(image):
    if image is None:
        return "Please provide an image."
    
    if not load_model_weights():
        return {"Error": 1.0}
    
    Image_pil = Image.fromarray(image).convert('L')
    input_tensor = transform(Image_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
    return {classes[i]: probabilities[i].item() for i in range(len(classes))}

interface = gr.Interface(
    fn=predict_gesture,
    inputs=gr.Image(label="Input Image (Upload or webcam)"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Gesture"),
    title="Hand Gesture Recognition",
    description="Upload an image or use your webcam to classify hand gestures! (Trained on the LeapGestRecog dataset)",
    
)

if __name__ == "__main__":
    interface.launch(server_port=7860,share=True)
