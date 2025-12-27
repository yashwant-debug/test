import cv2
import numpy as np
from config import DATA_CONFIG

class FaceDetector:
    def __init__(self, method='opencv'):
        """
        Initialize face detector
        Methods: 'opencv' (default, most reliable)
        """
        self.method = method
        self.confidence_threshold = DATA_CONFIG['face_detection_confidence']
        self.min_face_size = (80, 80)  # Minimum face size
        self.quality_threshold = DATA_CONFIG.get('face_quality_threshold', 0.7)
        self.blur_threshold = DATA_CONFIG.get('blur_threshold', 100)
        
        # Load OpenCV face cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Backup cascade for profile faces
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )
        
        # Eye cascade for face quality assessment
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
    
    def detect_faces(self, image):
        """
        Detect faces in image and return face regions with quality scores
        Returns: List of (x, y, w, h, confidence, quality_score) tuples
        """
        return self._detect_opencv_enhanced(image)
    
    def _detect_opencv_enhanced(self, image):
        """Enhanced face detection with quality assessment"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect frontal faces with multiple scale factors for better detection
        detected_faces = []
        
        # Primary detection with strict parameters
        faces_strict = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05,  # Smaller scale factor for better detection
            minNeighbors=6,    # More neighbors for better quality
            minSize=self.min_face_size,
            maxSize=(300, 300),  # Limit max size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Secondary detection with relaxed parameters
        faces_relaxed = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=4, 
            minSize=(60, 60),
            maxSize=(400, 400),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Combine and filter detections
        all_faces = list(faces_strict) + list(faces_relaxed)
        filtered_faces = self._filter_overlapping_faces(all_faces)
        
        faces = []
        for (x, y, w, h) in filtered_faces:
            # Calculate quality score
            quality_score = self._assess_face_quality(gray, x, y, w, h)
            
            # Only include faces above quality threshold
            if quality_score >= self.quality_threshold:
                faces.append((x, y, w, h, 1.0, quality_score))
        
        # If no high-quality frontal faces found, try profile detection
        if not faces:
            profile_faces = self.profile_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=self.min_face_size
            )
            for (x, y, w, h) in profile_faces:
                quality_score = self._assess_face_quality(gray, x, y, w, h)
                if quality_score >= self.quality_threshold * 0.8:  # Lower threshold for profiles
                    faces.append((x, y, w, h, 0.8, quality_score))
        
        # Sort by quality score (highest first)
        faces.sort(key=lambda x: x[5], reverse=True)
        
        return faces
    
    def _filter_overlapping_faces(self, faces):
        """Filter overlapping face detections using Non-Maximum Suppression"""
        if len(faces) == 0:
            return []
        
        # Convert to format needed for NMS
        boxes = []
        for (x, y, w, h) in faces:
            boxes.append([x, y, x + w, y + h])
        
        boxes = np.array(boxes, dtype=np.float32)
        
        # Calculate areas
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        
        # Sort by bottom-right y-coordinate
        indices = np.argsort(boxes[:, 3])
        
        keep = []
        while len(indices) > 0:
            # Pick the last index
            last = len(indices) - 1
            i = indices[last]
            keep.append(i)
            
            # Find the largest coordinates for intersection rectangle
            xx1 = np.maximum(boxes[i, 0], boxes[indices[:last], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[indices[:last], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[indices[:last], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[indices[:last], 3])
            
            # Compute width and height of intersection
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            
            # Compute intersection over union
            intersection = w * h
            union = areas[i] + areas[indices[:last]] - intersection
            overlap = intersection / union
            
            # Delete all indices with IoU > threshold
            indices = np.delete(indices, np.concatenate(([last], np.where(overlap > 0.3)[0])))
        
        # Convert back to original format
        filtered_faces = []
        for i in keep:
            x, y, x2, y2 = boxes[i]
            filtered_faces.append((int(x), int(y), int(x2 - x), int(y2 - y)))
        
        return filtered_faces
    
    def _assess_face_quality(self, gray_image, x, y, w, h):
        """
        Assess the quality of a detected face
        Returns quality score between 0 and 1
        """
        face_roi = gray_image[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            return 0.0
        
        quality_scores = []
        
        # 1. Blur detection using Laplacian variance
        laplacian_var = cv2.Laplacian(face_roi, cv2.CV_64F).var()
        blur_score = min(1.0, laplacian_var / self.blur_threshold)
        quality_scores.append(blur_score * 0.3)  # 30% weight
        
        # 2. Brightness assessment
        mean_brightness = np.mean(face_roi)
        brightness_range = DATA_CONFIG.get('brightness_range', (50, 200))
        if brightness_range[0] <= mean_brightness <= brightness_range[1]:
            brightness_score = 1.0
        else:
            brightness_score = max(0.0, 1.0 - abs(mean_brightness - 125) / 125)
        quality_scores.append(brightness_score * 0.2)  # 20% weight
        
        # 3. Contrast assessment
        contrast = np.std(face_roi) / 255.0
        contrast_threshold = DATA_CONFIG.get('contrast_threshold', 0.3)
        contrast_score = min(1.0, contrast / contrast_threshold)
        quality_scores.append(contrast_score * 0.2)  # 20% weight
        
        # 4. Face size score (larger faces are generally better)
        face_area = w * h
        optimal_area = 150 * 150  # Optimal face size
        size_score = min(1.0, face_area / optimal_area)
        quality_scores.append(size_score * 0.15)  # 15% weight
        
        # 5. Eye detection (indicates frontal face)
        eyes = self.eye_cascade.detectMultiScale(face_roi, scaleFactor=1.1, minNeighbors=3)
        eye_score = min(1.0, len(eyes) / 2.0)  # Expect 2 eyes
        quality_scores.append(eye_score * 0.15)  # 15% weight
        
        return sum(quality_scores)
    
    def extract_face(self, image, face_coords, padding=20):
        """
        Extract face region from image with padding and preprocessing
        """
        if len(face_coords) >= 4:
            x, y, w, h = face_coords[:4]
        else:
            return None
        
        height, width = image.shape[:2]
        
        # Add padding
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)
        
        # Extract face region
        face = image[y1:y2, x1:x2]
        
        if face.size == 0:
            return None
        
        # Resize to standard size
        face_resized = cv2.resize(face, DATA_CONFIG['image_size'])
        
        # Keep as BGR for compatibility - don't normalize here
        # The recognition system will handle normalization
        return face_resized
    
    def detect_and_extract_faces(self, image):
        """
        Detect faces and extract the best quality face
        Returns: Dictionary with face data or None
        """
        faces = self.detect_faces(image)
        
        if not faces:
            return None
        
        # Get the highest quality face
        best_face = faces[0]  # Already sorted by quality
        x, y, w, h, confidence, quality = best_face
        
        # Extract face - keep as BGR uint8
        face_image = self.extract_face(image, (x, y, w, h))
        
        if face_image is None:
            return None
        
        return {
            'face': face_image,  # BGR uint8 image
            'coords': (x, y, w, h),
            'confidence': confidence,
            'quality': quality
        }