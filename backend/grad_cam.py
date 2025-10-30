"""
Grad-CAM (Gradient-weighted Class Activation Mapping) implementation
for visualizing which parts of an image the model focuses on.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class GradCAM:
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM
        
        Args:
            model: The neural network model
            target_layer: The layer to compute gradients from (typically the last conv layer)
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks - using full backward hook to avoid deprecation warning
        self.forward_handle = self.target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Hook to save the forward activation"""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Hook to save the backward gradient"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Preprocessed input image tensor (1, C, H, W)
            target_class: Target class index (if None, uses predicted class)
            
        Returns:
            cam: Grad-CAM heatmap (H, W) normalized to [0, 1]
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        one_hot = torch.zeros_like(output)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().numpy()  # (C, H, W)
        activations = self.activations[0].cpu().numpy()  # (C, H, W)
        
        # Compute weights (global average pooling of gradients)
        weights = np.mean(gradients, axis=(1, 2))  # (C,)
        
        # Compute weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)  # (H, W)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU (only positive influence)
        cam = np.maximum(cam, 0)
        
        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def generate_heatmap_overlay(self, original_image, cam, colormap=cv2.COLORMAP_JET, alpha=0.4):
        """
        Create a heatmap overlay on the original image
        
        Args:
            original_image: PIL Image or numpy array of original image
            cam: Grad-CAM heatmap
            colormap: OpenCV colormap to use
            alpha: Transparency of overlay (0 = transparent, 1 = opaque)
            
        Returns:
            overlay: PIL Image with heatmap overlay
        """
        # Convert PIL to numpy if needed
        if isinstance(original_image, Image.Image):
            original_image = np.array(original_image)
        
        # Resize CAM to match original image size
        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Superimpose heatmap on original image
        overlay = heatmap * alpha + original_image * (1 - alpha)
        overlay = np.uint8(overlay)
        
        return Image.fromarray(overlay)


def get_gradcam_for_efficientnet(model):
    """
    Get the appropriate target layer for Grad-CAM in EfficientNet models
    
    Args:
        model: EfficientNet model
        
    Returns:
        target_layer: The last convolutional layer
    """
    # For EfficientNet, the last conv layer is typically in features
    # EfficientNet structure: features -> avgpool -> classifier
    target_layer = model.features[-1]  # Last block in features
    return target_layer


def generate_gradcam_visualization(model, image_tensor, original_image, target_class=None):
    """
    Convenience function to generate Grad-CAM visualization
    
    Args:
        model: The trained model
        image_tensor: Preprocessed input tensor
        original_image: Original PIL Image
        target_class: Target class (None for predicted class)
        
    Returns:
        overlay: PIL Image with heatmap overlay
        cam: Raw CAM array
    """
    # Get target layer
    target_layer = get_gradcam_for_efficientnet(model)
    
    # Create Grad-CAM object
    grad_cam = GradCAM(model, target_layer)
    
    # Generate CAM
    cam = grad_cam.generate_cam(image_tensor, target_class)
    
    # Create overlay
    overlay = grad_cam.generate_heatmap_overlay(original_image, cam)
    
    return overlay, cam
