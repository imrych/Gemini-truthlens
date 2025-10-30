"""
Gemini AI Analyzer for Deepfake Detection
Replaces the PyTorch model with Gemini AI for image analysis
"""
import os
import base64
import json
from PIL import Image
import io
import google.generativeai as genai


class GeminiAnalyzer:
    def __init__(self):
        """Initialize Gemini AI analyzer"""
        self.enabled = False
        self.model = None
        
        # Load API key from environment variable
        api_key = os.environ.get('GEMINI_API_KEY')
        
        if not api_key:
            # Try to load from .env file
            env_file = os.path.join(os.path.dirname(__file__), '.env')
            if os.path.exists(env_file):
                with open(env_file, 'r') as f:
                    for line in f:
                        if line.startswith('GEMINI_API_KEY='):
                            api_key = line.split('=', 1)[1].strip().strip('"').strip("'")
                            break
        
        if api_key:
            try:
                genai.configure(api_key=api_key)
                # Use gemini-2.5-flash - stable model with image support
                self.model = genai.GenerativeModel('gemini-2.5-flash')
                self.enabled = True
                print("[OK] Gemini AI initialized successfully (gemini-2.5-flash)")
            except Exception as e:
                print(f"[ERROR] Gemini initialization error: {e}")
                self.enabled = False
        else:
            print("[WARNING] Gemini API key not found. Set GEMINI_API_KEY environment variable.")
            self.enabled = False
    
    def analyze_deepfake(self, image_path):
        """
        Analyze an image for deepfake detection using Gemini AI
        
        Args:
            image_path: Path to the image file
            
        Returns:
            dict: Analysis results with prediction, confidence, and reasoning
        """
        if not self.enabled:
            return {
                'success': False,
                'error': 'Gemini AI not enabled. Please configure API key.'
            }
        
        try:
            # Load the image
            image = Image.open(image_path)
            
            # Convert unsupported formats (like MPO) to RGB JPEG
            if image.format in ['MPO', 'WEBP'] or image.mode not in ['RGB', 'RGBA']:
                print(f"[WARNING] Converting {image.format}/{image.mode} to RGB for Gemini compatibility")
                # Convert to RGB
                if image.mode == 'RGBA':
                    # Create white background for transparency
                    background = Image.new('RGB', image.size, (255, 255, 255))
                    background.paste(image, mask=image.split()[3] if len(image.split()) == 4 else None)
                    image = background
                else:
                    image = image.convert('RGB')
            
            # Create the prompt for deepfake detection with detailed analysis
            prompt = """Analyze this image for signs of AI generation or manipulation (deepfake detection).

Please provide your analysis in the following JSON format:
{
    "prediction": "REAL" or "FAKE",
    "confidence": <number between 0-100>,
    "reasoning": "<detailed 3-4 sentence explanation of why you made this determination>",
    "why_real": "<specific reasons if REAL: natural features, consistent lighting, etc.>",
    "why_fake": "<specific reasons if FAKE: artifacts, inconsistencies, AI patterns, etc.>",
    "indicators": [
        "<specific indicator 1 with location>",
        "<specific indicator 2 with location>",
        "<specific indicator 3 with location>"
    ],
    "suspicious_areas": [
        {"location": "face/eyes/mouth/hair/background/edges", "description": "what looks suspicious", "severity": "low/medium/high"},
        {"location": "...", "description": "...", "severity": "..."}
    ],
    "technical_analysis": {
        "facial_features": "<analysis of eyes, nose, mouth, skin>",
        "lighting_consistency": "<analysis of shadows and light sources>",
        "edge_quality": "<analysis of boundaries and transitions>",
        "artifacts": "<any digital artifacts or glitches found>",
        "texture_patterns": "<analysis of skin/hair/clothing textures>"
    }
}

Look for these indicators:
- **Face**: Unnatural eyes (asymmetry, weird reflections, odd pupil shapes), teeth irregularities, skin texture (too smooth/plastic, pores missing)
- **Edges**: Blurring around face/hair boundaries, inconsistent transitions
- **Lighting**: Inconsistent shadows, multiple light sources that don't match, unnatural highlights
- **Background**: Warped or inconsistent objects, unnatural patterns
- **Artifacts**: Digital glitches, compression artifacts, AI generation patterns
- **Proportions**: Unusual facial proportions, distorted features
- **Textures**: Repetitive patterns, unnatural color gradients, overly smooth areas

Be extremely detailed and specific about LOCATIONS (e.g., "left eye", "hair boundary near forehead", "right cheek area")."""

            # Send to Gemini
            response = self.model.generate_content([prompt, image])
            
            # Parse the response
            response_text = response.text.strip()
            
            # Extract JSON from markdown code blocks if present
            if '```json' in response_text:
                json_start = response_text.find('```json') + 7
                json_end = response_text.find('```', json_start)
                response_text = response_text[json_start:json_end].strip()
            elif '```' in response_text:
                json_start = response_text.find('```') + 3
                json_end = response_text.find('```', json_start)
                response_text = response_text[json_start:json_end].strip()
            
            # Parse JSON response
            try:
                analysis = json.loads(response_text)
            except json.JSONDecodeError:
                # If JSON parsing fails, try to extract key information
                analysis = self._parse_text_response(response_text)
            
            # Validate and format the response
            prediction = analysis.get('prediction', 'UNKNOWN').upper()
            if prediction not in ['REAL', 'FAKE']:
                prediction = 'UNKNOWN'
            
            confidence = float(analysis.get('confidence', 50.0))
            confidence = max(0.0, min(100.0, confidence))  # Clamp between 0-100
            
            # Calculate probabilities
            if prediction == 'FAKE':
                fake_prob = confidence
                real_prob = 100 - confidence
            elif prediction == 'REAL':
                real_prob = confidence
                fake_prob = 100 - confidence
            else:
                real_prob = 50.0
                fake_prob = 50.0
            
            result = {
                'success': True,
                'prediction': prediction,
                'confidence': round(confidence, 2),
                'real_probability': round(real_prob, 2),
                'fake_probability': round(fake_prob, 2),
                'reasoning': analysis.get('reasoning', 'Analysis completed'),
                'why_real': analysis.get('why_real', ''),
                'why_fake': analysis.get('why_fake', ''),
                'indicators': analysis.get('indicators', []),
                'suspicious_areas': analysis.get('suspicious_areas', []),
                'technical_analysis': analysis.get('technical_analysis', {}),
                'analysis': analysis.get('reasoning', 'Analysis completed'),
                'detection_method': 'Gemini AI'
            }
            
            # Generate an enhanced visual overlay with marked suspicious areas
            if prediction != 'UNKNOWN':
                heatmap_base64 = self._create_enhanced_overlay(
                    image, 
                    prediction, 
                    confidence,
                    analysis.get('suspicious_areas', [])
                )
                if heatmap_base64:
                    result['heatmap'] = heatmap_base64
            
            return result
            
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            print(f"Gemini analysis error: {error_trace}")
            return {
                'success': False,
                'error': str(e),
                'trace': error_trace
            }
    
    def _parse_text_response(self, text):
        """Parse non-JSON text response from Gemini"""
        analysis = {
            'prediction': 'UNKNOWN',
            'confidence': 50.0,
            'reasoning': text,
            'indicators': []
        }
        
        # Try to extract prediction
        text_upper = text.upper()
        if 'FAKE' in text_upper or 'AI-GENERATED' in text_upper or 'MANIPULATED' in text_upper:
            analysis['prediction'] = 'FAKE'
            # Try to extract confidence
            if 'HIGHLY' in text_upper or 'DEFINITELY' in text_upper:
                analysis['confidence'] = 85.0
            elif 'LIKELY' in text_upper or 'PROBABLY' in text_upper:
                analysis['confidence'] = 70.0
        elif 'REAL' in text_upper or 'AUTHENTIC' in text_upper or 'GENUINE' in text_upper:
            analysis['prediction'] = 'REAL'
            if 'HIGHLY' in text_upper or 'DEFINITELY' in text_upper:
                analysis['confidence'] = 85.0
            elif 'LIKELY' in text_upper or 'PROBABLY' in text_upper:
                analysis['confidence'] = 70.0
        
        return analysis
    
    def _create_enhanced_overlay(self, image, prediction, confidence, suspicious_areas):
        """Create an enhanced visual overlay with marked suspicious areas"""
        try:
            from PIL import ImageDraw, ImageFont
            import random
            
            # Create a copy of the image
            overlay = image.copy().convert('RGB')
            width, height = overlay.size
            
            # Create a semi-transparent overlay
            from PIL import Image as PILImage
            heatmap_layer = PILImage.new('RGBA', (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(heatmap_layer)
            
            # Color based on prediction
            base_color = (255, 50, 50) if prediction == 'FAKE' else (50, 255, 50)
            
            # If we have specific suspicious areas, mark them
            if suspicious_areas and isinstance(suspicious_areas, list):
                for area in suspicious_areas:
                    if isinstance(area, dict):
                        location = area.get('location', '').lower()
                        severity = area.get('severity', 'medium').lower()
                        
                        # Determine intensity based on severity
                        if severity == 'high':
                            alpha = 120
                            border_width = 4
                        elif severity == 'medium':
                            alpha = 80
                            border_width = 3
                        else:
                            alpha = 50
                            border_width = 2
                        
                        # Map location to approximate image regions
                        region = self._get_region_coordinates(width, height, location)
                        if region:
                            x1, y1, x2, y2 = region
                            # Draw semi-transparent rectangle
                            draw.rectangle(
                                [(x1, y1), (x2, y2)],
                                fill=(*base_color, alpha),
                                outline=(255, 255, 0, 200),
                                width=border_width
                            )
            else:
                # No specific areas - create a general intensity map
                # Higher confidence = more intense overlay
                alpha = int(30 + (confidence * 0.4))  # 30-70 range
                
                # Create gradient effect from center
                for y in range(0, height, 20):
                    for x in range(0, width, 20):
                        # Calculate distance from center
                        center_x, center_y = width // 2, height // 2
                        dist = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
                        max_dist = ((width // 2) ** 2 + (height // 2) ** 2) ** 0.5
                        
                        # More intense in center
                        intensity = int(alpha * (1 - dist / max_dist))
                        if intensity > 20:
                            draw.ellipse(
                                [(x, y), (x + 15, y + 15)],
                                fill=(*base_color, intensity)
                            )
            
            # Composite the layers
            overlay = overlay.convert('RGBA')
            overlay = PILImage.alpha_composite(overlay, heatmap_layer)
            overlay = overlay.convert('RGB')
            
            # Add text label
            try:
                font = ImageFont.truetype("arial.ttf", 32)
            except:
                font = ImageFont.load_default()
            
            draw = ImageDraw.Draw(overlay)
            label = f"{prediction} ({confidence:.1f}%)"
            label_color = (255, 255, 255)
            
            # Draw text with background
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            
            padding = 10
            text_bg_coords = [
                (10, 10),
                (10 + text_width + padding * 2, 10 + text_height + padding * 2)
            ]
            draw.rectangle(text_bg_coords, fill=(0, 0, 0, 180))
            draw.text((10 + padding, 10 + padding), label, fill=label_color, font=font)
            
            # Convert to base64
            buffer = io.BytesIO()
            overlay.save(buffer, format='PNG')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            
            return f"data:image/png;base64,{image_base64}"
            
        except Exception as e:
            print(f"Error creating enhanced overlay: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _get_region_coordinates(self, width, height, location):
        """Map text location to approximate image coordinates"""
        regions = {
            'face': (width * 0.25, height * 0.2, width * 0.75, height * 0.7),
            'eyes': (width * 0.3, height * 0.3, width * 0.7, height * 0.45),
            'left eye': (width * 0.3, height * 0.3, width * 0.45, height * 0.45),
            'right eye': (width * 0.55, height * 0.3, width * 0.7, height * 0.45),
            'nose': (width * 0.4, height * 0.4, width * 0.6, height * 0.55),
            'mouth': (width * 0.35, height * 0.55, width * 0.65, height * 0.65),
            'hair': (width * 0.2, height * 0.05, width * 0.8, height * 0.3),
            'forehead': (width * 0.3, height * 0.15, width * 0.7, height * 0.35),
            'cheek': (width * 0.25, height * 0.4, width * 0.75, height * 0.6),
            'left cheek': (width * 0.25, height * 0.4, width * 0.45, height * 0.6),
            'right cheek': (width * 0.55, height * 0.4, width * 0.75, height * 0.6),
            'chin': (width * 0.35, height * 0.6, width * 0.65, height * 0.75),
            'ears': (width * 0.15, height * 0.35, width * 0.85, height * 0.55),
            'background': (0, 0, width, height),
            'edges': (0, 0, width, height),
        }
        
        for key in regions:
            if key in location:
                return regions[key]
        
        return None
    
    def _create_analysis_overlay(self, image, prediction, confidence):
        """Create a simple visual overlay indicating the analysis result"""
        try:
            from PIL import ImageDraw, ImageFont
            
            # Create a copy of the image
            overlay = image.copy().convert('RGB')
            draw = ImageDraw.Draw(overlay, 'RGBA')
            
            # Add colored overlay based on prediction
            width, height = overlay.size
            overlay_color = (255, 0, 0, 50) if prediction == 'FAKE' else (0, 255, 0, 50)
            draw.rectangle([(0, 0), (width, height)], fill=overlay_color)
            
            # Convert to base64
            buffer = io.BytesIO()
            overlay.save(buffer, format='PNG')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            
            return f"data:image/png;base64,{image_base64}"
            
        except Exception as e:
            print(f"Error creating overlay: {e}")
            return None
