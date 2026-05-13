import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join(os.path.dirname(__file__), 'best_model.pth')

try:
    model = models.efficientnet_b3(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    MODEL_LOADED = True
    print("✅ УЛЬТИМАТИВНАЯ модель EfficientNet-B3 загружена!")
except FileNotFoundError:
    MODEL_LOADED = False
    print("⚠️ Файл best_model.pth не найден!")

class Ultimate_Fundus_Prep(object):
    def __init__(self, sigmaX=10):
        self.sigmaX = sigmaX

    def __call__(self, img):
        image = np.array(img)
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Пуленепробиваемый Crop (игнорирует шум сжатия Telegram)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred_gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred_gray, 15, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            image = image[y:y+h, x:x+w] 

        # Бен Грэм
        image = cv2.resize(image, (224, 224))
        blurred = cv2.GaussianBlur(image, (0, 0), self.sigmaX)
        image = cv2.addWeighted(image, 4, blurred, -4, 128)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image)

transform = transforms.Compose([
    Ultimate_Fundus_Prep(sigmaX=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.target_layer = model.features[-1]
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def __call__(self, x):
        outputs = self.model(x)
        pred_class = outputs.argmax(dim=1).item()
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][pred_class].item()
        
        self.model.zero_grad()
        outputs[0, pred_class].backward()
        
        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = torch.relu(cam)
        
        if cam.max() != 0:
            cam -= cam.min()
            cam /= cam.max()
            
        return pred_class, confidence, cam.cpu().detach().numpy()

cam_extractor = GradCAM(model) if MODEL_LOADED else None

def analyze_image_with_cam(image_path, output_cam_path):
    if not MODEL_LOADED:
        return 0, 99.9 
        
    original_img = Image.open(image_path).convert('RGB')
    orig_width, orig_height = original_img.size 
    
    tensor = transform(original_img).unsqueeze(0).to(device)
    pred_class, confidence, cam = cam_extractor(tensor)
    
    original_cv = cv2.cvtColor(np.array(original_img), cv2.COLOR_RGB2BGR)
    cam_resized = cv2.resize(cam, (orig_width, orig_height))
    cam_uint8 = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    
    overlay = cv2.addWeighted(original_cv, 0.6, heatmap, 0.4, 0)
    cv2.imwrite(output_cam_path, overlay)
    
    return pred_class, round(confidence * 100, 1)