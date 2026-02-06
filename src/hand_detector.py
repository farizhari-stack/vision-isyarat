"""
Hand Detector Module
Menggunakan MediaPipe Tasks API untuk mendeteksi tangan dan extract landmarks
Compatible with MediaPipe 0.10.14+ (Tasks API only)
"""

import cv2
import numpy as np
import os
import urllib.request


class HandDetector:
    """
    Class untuk mendeteksi tangan menggunakan MediaPipe Tasks API
    """
    
    # Hand landmark connections for drawing
    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),     # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),     # Index
        (0, 9), (9, 10), (10, 11), (11, 12), # Middle
        (0, 13), (13, 14), (14, 15), (15, 16), # Ring
        (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
        (5, 9), (9, 13), (13, 17)            # Palm
    ]
    
    def __init__(self, mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        """
        Inisialisasi Hand Detector
        
        Args:
            mode: Static mode (True) atau video mode (False)
            max_hands: Maksimal jumlah tangan yang dideteksi
            detection_confidence: Threshold confidence untuk deteksi
            tracking_confidence: Threshold confidence untuk tracking
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        self.results = None
        self.timestamp = 0
        
        # Landmark indices untuk setiap jari
        self.tip_ids = [4, 8, 12, 16, 20]  # Ujung jari
        self.finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
        
        # Import MediaPipe Tasks
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            import mediapipe as mp
            
            self.mp = mp
            self.vision = vision
            self.python = python
        except ImportError as e:
            raise ImportError(f"MediaPipe Tasks API not available: {e}\nRun: pip install mediapipe")
        
        # Download model if needed
        model_path = self._get_model_path()
        
        # Create detector
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        if mode:
            # Image mode
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence
            )
        else:
            # Video mode
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_confidence,
                min_hand_presence_confidence=detection_confidence,
                min_tracking_confidence=tracking_confidence
            )
        
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.use_tasks = True # Flag for compatibility with main.py
        print("[OK] MediaPipe Hand Landmarker initialized")
    
    def _get_model_path(self):
        """Get path to hand landmarker model, download if needed"""
        model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        model_path = os.path.join(model_dir, 'hand_landmarker.task')
        
        if not os.path.exists(model_path):
            os.makedirs(model_dir, exist_ok=True)
            print("[INFO] Downloading hand landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            try:
                urllib.request.urlretrieve(url, model_path)
                print("[INFO] Model downloaded successfully!")
            except Exception as e:
                raise RuntimeError(f"Failed to download model: {e}")
        
        return os.path.abspath(model_path)
    
    def find_hands(self, frame, draw=True):
        """
        Mendeteksi tangan dalam frame
        
        Args:
            frame: Frame gambar BGR dari OpenCV
            draw: Apakah menggambar landmarks di frame
            
        Returns:
            frame: Frame dengan landmarks (jika draw=True)
            results: Hasil deteksi
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        
        # Detect hands
        self.timestamp += 33  # ~30fps
        
        if self.mode:
            self.results = self.detector.detect(mp_image)
        else:
            self.results = self.detector.detect_for_video(mp_image, self.timestamp)
        
        # Draw landmarks if requested
        if draw and self.results and self.results.hand_landmarks:
            self._draw_landmarks(frame)
        
        return frame, self.results
    
    def _draw_landmarks(self, frame):
        """Draw hand landmarks on frame"""
        h, w, c = frame.shape
        
        for hand_landmarks in self.results.hand_landmarks:
            # Draw points
            for i, landmark in enumerate(hand_landmarks):
                x, y = int(landmark.x * w), int(landmark.y * h)
                
                # Different colors for different parts
                if i == 0:  # Wrist
                    color = (255, 0, 0)  # Blue
                elif i in self.tip_ids:  # Fingertips
                    color = (0, 255, 0)  # Green
                else:
                    color = (0, 165, 255)  # Orange
                
                cv2.circle(frame, (x, y), 5, color, -1)
                cv2.circle(frame, (x, y), 7, (255, 255, 255), 1)
            
            # Draw connections
            for connection in self.HAND_CONNECTIONS:
                start = hand_landmarks[connection[0]]
                end = hand_landmarks[connection[1]]
                x1, y1 = int(start.x * w), int(start.y * h)
                x2, y2 = int(end.x * w), int(end.y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    def get_hand_landmarks(self, frame, hand_no=0):
        """
        Mendapatkan posisi landmarks tangan
        
        Args:
            frame: Frame gambar
            hand_no: Index tangan (0 untuk tangan pertama)
            
        Returns:
            landmarks: List of (id, x, y) untuk setiap landmark
        """
        landmarks = []
        h, w, c = frame.shape
        
        if self.results and self.results.hand_landmarks:
            if hand_no < len(self.results.hand_landmarks):
                hand = self.results.hand_landmarks[hand_no]
                for id, lm in enumerate(hand):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarks.append((id, cx, cy))
        
        return landmarks
    
    def count_fingers(self, landmarks, handedness="Right"):
        """
        Menghitung jumlah jari yang terangkat dengan logika geometri (jarak)
        Lebih akurat dibanding sekedar koordinat X/Y
        """
        if len(landmarks) < 21:
            return [0, 0, 0, 0, 0], 0
        
        fingers = []
        
        # Helper: Hitung jarak Euclidean 2D
        def dist(p1_idx, p2_idx):
            x1, y1 = landmarks[p1_idx][1], landmarks[p1_idx][2]
            x2, y2 = landmarks[p2_idx][1], landmarks[p2_idx][2]
            return ((x1 - x2)**2 + (y1 - y2)**2)**0.5
            
        # 1. THUMB (Jempol)
        # Logika: Cek jarak Thumb Tip ke Index Knuckle (MCP)
        # Jika Jauh = Terbuka, Dekat = Tertutup
        # Kita bandingkan jarak ThumbTip-IndexMCP dengan ThumbIP-IndexMCP
        
        # Titik referensi
        thumb_tip = 4
        thumb_ip = 3
        index_mcp = 5
        pinky_mcp = 17
        wrist = 0
        
        # Cara 1: Jarak Thumb Tip ke Pinky MCP (Jauh = Open)
        d_tip_pinky = dist(thumb_tip, pinky_mcp)
        d_ip_pinky = dist(thumb_ip, pinky_mcp)
        
        # Cara 2: Offset horizontal/vertikal relatif (adaptive)
        # Jika Jempol terbuka, biasanya ia menjauh dari telapak
        
        # Hybrid Logic untuk Jempol:
        # Jika Jarak Tip ke Pinky MCP lebih besar drpd IP ke Pinky MCP -> Kemungkinan besar Buka
        if d_tip_pinky > d_ip_pinky * 1.1: # 10% margin
            fingers.append(1)
        else:
            fingers.append(0)
            
        # 2. OTHER FINGERS
        # Logika: Jarak Tip ke Wrist harus lebih besar dari PIP ke Wrist
        # Ini robust terhadap rotasi tangan (selama tidak pointing ke arah kamera/z-axis ekstrim)
        
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18] # Pakai PIP (sendi tengah)
        
        for tip, pip in zip(finger_tips, finger_pips):
            # Cek apakah Tip lebih jauh dari Wrist dibanding PIP
            if dist(tip, wrist) > dist(pip, wrist) * 1.1: # margin
                fingers.append(1)
            else:
                fingers.append(0)
        
        count = sum(fingers)
        return fingers, count

    def fingers_up_from_landmarks(self, landmarks_list):
        """
        Wrapper untuk count_fingers yang menerima list of landmarks [id, x, y]
        """
        return self.count_fingers(landmarks_list)[0]
    
    def get_handedness(self, hand_no=0):
        """
        Mendapatkan informasi tangan kanan atau kiri
        
        Args:
            hand_no: Index tangan
            
        Returns:
            handedness: "Right" atau "Left"
        """
        if self.results and self.results.handedness:
            if hand_no < len(self.results.handedness):
                return self.results.handedness[hand_no][0].category_name
        return "Right"
    
    def get_bounding_box(self, landmarks, padding=20):
        """
        Mendapatkan bounding box dari tangan
        
        Args:
            landmarks: List of landmarks
            padding: Padding tambahan untuk box
            
        Returns:
            bbox: (x, y, w, h) dari bounding box
        """
        if len(landmarks) == 0:
            return None
        
        x_coords = [lm[1] for lm in landmarks]
        y_coords = [lm[2] for lm in landmarks]
        
        x_min = max(0, min(x_coords) - padding)
        y_min = max(0, min(y_coords) - padding)
        x_max = max(x_coords) + padding
        y_max = max(y_coords) + padding
        
        return (x_min, y_min, x_max - x_min, y_max - y_min)
    
    def get_finger_distances(self, landmarks):
        """
        Menghitung jarak antar ujung jari
        
        Args:
            landmarks: List of landmarks
            
        Returns:
            distances: Dictionary berisi jarak antar jari
        """
        if len(landmarks) < 21:
            return {}
        
        distances = {}
        thumb_tip = np.array([landmarks[4][1], landmarks[4][2]])
        
        for i, tip_id in enumerate(self.tip_ids[1:], 1):
            finger_tip = np.array([landmarks[tip_id][1], landmarks[tip_id][2]])
            dist = np.linalg.norm(thumb_tip - finger_tip)
            distances[f'thumb_to_{self.finger_names[i].lower()}'] = dist
        
        return distances
