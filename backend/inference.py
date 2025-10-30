import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import base64
from io import BytesIO
from grad_cam import generate_gradcam_visualization
import warnings
import os

# Suppress PyTorch warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

class DeepfakeDetector:
    def __init__(self, model_path='best_model.pth', device=None):
        """Initialize the deepfake detection model"""
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # If model_path is relative, make it absolute from backend directory
        if not os.path.isabs(model_path):
            model_path = os.path.abspath(model_path)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load the model architecture (EfficientNet-B4 based on your README)
        self.model = models.efficientnet_b4(pretrained=False)
        num_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(num_features, 2)  # Binary classification: Real vs Fake
        
        # Load the trained weights
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'backbone' in str(list(checkpoint.keys())[0]):
                    # Model was saved with a wrapper, extract the backbone
                    state_dict = {}
                    for key, value in checkpoint.items():
                        if key.startswith('backbone.'):
                            new_key = key.replace('backbone.', '')
                            state_dict[new_key] = value
                        else:
                            state_dict[key] = value
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            self.model.load_state_dict(state_dict, strict=False)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def predict_image(self, image_path, generate_heatmap=True):
        """
        Predict if an image is real or fake
        
        Args:
            image_path: Path to the image file or PIL Image object
            generate_heatmap: Whether to generate Grad-CAM heatmap
            
        Returns:
            dict: Contains prediction, confidence, label, and optional heatmap
        """
        try:
            # Load and preprocess image
            if isinstance(image_path, str):
                image = Image.open(image_path).convert('RGB')
            else:
                image = image_path.convert('RGB')
            
            # Keep original image for heatmap
            original_image = image.copy()
            
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
            # Get results
            is_fake = predicted.item() == 1
            confidence_score = confidence.item() * 100
            
            result = {
                'prediction': 'FAKE' if is_fake else 'REAL',
                'confidence': round(confidence_score, 2),
                'fake_probability': round(probabilities[0][1].item() * 100, 2),
                'real_probability': round(probabilities[0][0].item() * 100, 2)
            }
            
            # Generate Grad-CAM heatmap if requested
            if generate_heatmap:
                try:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        target_class = predicted.item()
                        overlay, cam = generate_gradcam_visualization(
                            self.model, 
                            image_tensor, 
                            original_image, 
                            target_class
                        )
                        
                        # Convert overlay to base64 for easy transmission
                        buffered = BytesIO()
                        overlay.save(buffered, format="PNG")
                        img_str = base64.b64encode(buffered.getvalue()).decode()
                        result['heatmap'] = f"data:image/png;base64,{img_str}"
                    
                except Exception as e:
                    print(f"Warning: Could not generate heatmap: {e}")
                    print("Continuing without heatmap visualization...")
                    result['heatmap'] = None
            else:
                result['heatmap'] = None
            
            return result
            
        except Exception as e:
            raise Exception(f"Error during prediction: {str(e)}")
    

