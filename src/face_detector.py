"""
Face Detector Module
Menggunakan MediaPipe Tasks API untuk mendeteksi wajah dan melakukan blurring
Compatible with MediaPipe 0.10.14+
"""

import cv2
import numpy as np
import os
import urllib.request
import time

class FaceDetector:
    """
    Class untuk mendeteksi wajah dan melakukan blurring
    """
    
    def __init__(self, mode=False, detection_confidence=0.5):
        """
        Inisialisasi Face Detector
        
        Args:
            mode: Static mode (True) atau video mode (False)
            detection_confidence: Threshold confidence
        """
        self.mode = mode
        self.detection_confidence = detection_confidence
        self.results = None
        self.timestamp = 0
        
        # Import MediaPipe Tasks
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            import mediapipe as mp
            
            self.mp = mp
            self.vision = vision
            self.python = python
        except ImportError as e:
            raise ImportError(f"MediaPipe Tasks API not available: {e}. Run: pip install mediapipe")
            
        # Download model
        model_path = self._get_model_path()
        
        # Create detector options
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        if mode:
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=detection_confidence
            )
        else:
            options = vision.FaceDetectorOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                min_detection_confidence=detection_confidence
            )
            
        self.detector = vision.FaceDetector.create_from_options(options)
        print("[OK] MediaPipe Face Detector initialized")
        
    def _get_model_path(self):
        """Get path to face detector model, download if needed"""
        model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        model_path = os.path.join(model_dir, 'blaze_face_short_range.tflite')
        
        if not os.path.exists(model_path):
            os.makedirs(model_dir, exist_ok=True)
            print("[INFO] Downloading face detector model...")
            url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
            try:
                urllib.request.urlretrieve(url, model_path)
                print("[INFO] Model downloaded successfully!")
            except Exception as e:
                raise RuntimeError(f"Failed to download model: {e}")
        
        return os.path.abspath(model_path)
    
    def find_faces(self, frame):
        """
        Mendeteksi wajah dalam frame
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        
        self.timestamp += 33
        
        if self.mode:
            self.results = self.detector.detect(mp_image)
        else:
            self.results = self.detector.detect_for_video(mp_image, int(time.time() * 1000))
            
        return self.results
        
    def blur_faces(self, frame, kernel_size=(99, 99)):
        """
        Mendeteksi dan memblur wajah yang ditemukan
        """
        h, w, c = frame.shape
        
        # Run detection
        self.find_faces(frame)
        
        if self.results and self.results.detections:
            for detection in self.results.detections:
                bbox = detection.bounding_box
                
                # Convert bbox to int
                x = int(bbox.origin_x)
                y = int(bbox.origin_y)
                bw = int(bbox.width)
                bh = int(bbox.height)
                
                # Clamp coordinates to frame
                x = max(0, x)
                y = max(0, y)
                bw = min(w - x, bw)
                bh = min(h - y, bh)
                
                if bw > 0 and bh > 0:
                    # Extract ROI
                    roi = frame[y:y+bh, x:x+bw]
                    
                    # Apply blur
                    roi = cv2.GaussianBlur(roi, kernel_size, 30)
                    
                    # Put back
                    frame[y:y+bh, x:x+bw] = roi
                    
                    # Optional: Draw rectangle to show it was detected (debug)
                    # cv2.rectangle(frame, (x, y), (x+bw, y+bh), (255, 255, 255), 1)
                    
        return frame
