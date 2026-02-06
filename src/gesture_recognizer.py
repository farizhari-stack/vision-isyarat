"""
Gesture Recognizer Module
Mengenali gesture tangan berdasarkan posisi jari
"""

import json
import os
import pickle
import numpy as np


class GestureRecognizer:
    """
    Class untuk mengenali gesture tangan
    """
    
    def __init__(self, mapping_file=None):
        """
        Inisialisasi Gesture Recognizer
        
        Args:
            mapping_file: Path ke file JSON mapping gesture
        """
        self.gestures = {}
        self.alphabet = {}
        self.last_gesture = None
        self.gesture_hold_count = 0
        self.last_gesture = None
        self.gesture_hold_count = 0
        self.hold_threshold = 10  # Berapa frame gesture harus stabil
        
        # ML Model
        self.model = None
        self.load_model() # Coba load model (default: models/gesture_classifier.pkl)
        
        # Load gesture mapping dari file
        if mapping_file and os.path.exists(mapping_file):
            self.load_mapping(mapping_file)
        else:
            # Default gestures jika file tidak ada
            self._init_default_gestures()
    
    def _init_default_gestures(self):
        """
        Inisialisasi gesture default
        Hanya A-Z (handled by logic), jadi dict ini kosong.
        """
        self.gestures = {}
        
        self.alphabet = {
            "A": "huruf A",
            "B": "huruf B",
            "C": "huruf C",
            "D": "huruf D",
            "E": "huruf E"
        }
    
    def load_mapping(self, filepath):
        """
        Load gesture mapping dari file JSON
        
        Args:
            filepath: Path ke file JSON
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.gestures = data.get('gestures', {})
                self.alphabet = data.get('alphabet', {})
            print(f"[INFO] Loaded {len(self.gestures)} gestures from {filepath}")
        except Exception as e:
            print(f"[ERROR] Failed to load gesture mapping: {e}")
            self._init_default_gestures()
            self._init_default_gestures()
    
    def load_model(self):
        """Load trained ML model"""
        try:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'gesture_classifier.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"[INFO] Loaded custom gesture model from {model_path}")
            else:
                print("[INFO] No custom model found. Using rule-based only.")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")

    def recognize_ml(self, landmarks):
        """
        Recognize gesture using ML model
        Args:
            landmarks: List of landmarks from HandDetector (pix or normalized depends on collection)
                       Here we expect what HandDetector provides.
                       Our training used: [lm.x, lm.y] (normalized from MediaPipe if available)
        """
        if not self.model:
            return None
            
        # Prepare feature vector
        # We need normalized coords. HandDetector.get_hand_landmarks returns pixels (id, x, y).
        # We need to access the source normalized landmarks if possible, OR
        # normalize them here based on bounding box. 
        
        # Ideally, we should receive normalized landmarks here.
        # But for now, let's assume we receive normalized ones or convertible ones.
        
        # Note: In main.py, we will modify it to pass normalized landmarks if possible.
        # The training data used: lm.x, lm.y (normalized from 0.0-1.0)
        
        # If input is list of (id, x, y) in pixels:
        # We can't easily convert back to precise normalized coords without image dims.
        # So we should modify main.py to pass the raw MediaPipe normalized landmarks object.
        
        # Let's assume 'landmarks' argument passed here is the list of normalized [x, y] flat list 
        # OR a list of objects with .x .y attributes.
        
        features = []
        try:
            # Check input type
            if isinstance(landmarks, list) and len(landmarks) == 21 and hasattr(landmarks[0], 'x'):
                 # It's a list of normalized landmark objects
                 for lm in landmarks:
                     features.extend([lm.x, lm.y])
            else:
                 # Unknown format or pixel tuples
                 return None
                 
            features = np.array([features])
            prediction = self.model.predict(features)[0]
            # probabilities = self.model.predict_proba(features)[0] # Optional: check confidence
            
            return {
                'id': prediction,
                'name': prediction, # Label is the name
                'speech': f"{prediction}", # Use label as speech too, or lookup mapping
                'fingers': [] # Fingers info not strictly needed for ML result
            }
        except Exception as e:
            # print(f"ML Prediction error: {e}")
            return None

    def _dist(self, p1, p2):
        """Calculate Euclidean distance between two points"""
        return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5

    def recognize(self, fingers, landmarks=None):
        """
        Mengenali gesture berdasarkan status jari ATAU ML ATAU Heuristik Alphabet
        
        Args:
            fingers: List of 5 values (1=terangkat, 0=tertutup)
            landmarks: Raw normalized landmarks for ML/Heuristics (optional)
        
        Returns:
            dict: Informasi gesture yang dikenali atau None
        """
        # Priority 1: ML Model
        if self.model and landmarks:
            result = self.recognize_ml(landmarks)
            if result:
                return result
        
        # Priority 2: Standard/Custom Rules (Pre-defined simple gestures)
        if len(fingers) == 5:
            for gesture_id, gesture_data in self.gestures.items():
                if fingers == gesture_data.get('fingers', []):
                    return {
                        'id': gesture_id,
                        'name': gesture_data.get('name', 'Unknown'),
                        'speech': gesture_data.get('speech', ''),
                        'fingers': fingers
                    }

        # Priority 3: Alphabet Rules (A-Z) - Requires Landmarks
        if landmarks:
            alphabet_result = self.detect_alphabet_rule_based(landmarks, fingers)
            if alphabet_result:
                return alphabet_result
        
        # Jika tidak ada yang cocok, return None agar tidak ada noise "X Jari"
        return None

    def detect_alphabet_rule_based(self, landmarks, fingers):
        """
        Deteksi huruf A-Z berdasarkan aturan geometri (ASL)
        """
        if not landmarks or len(landmarks) < 21:
            return None
            
        # Helper accessors
        # Landmarks: 0=Wrist, 4=ThumbTip, 8=IndexTip, 12=MidTip, 16=RingTip, 20=PinkyTip
        # Joints: 3=ThumbIP, 2=ThumbMPC, 5=IndexMCP, 6=IndexPIP, etc.
        
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]
        
        index_mcp = landmarks[5]
        middle_mcp = landmarks[9]
        
        # Logic Helpers
        thumb_open = fingers[0]
        index_open = fingers[1]
        mid_open = fingers[2]
        ring_open = fingers[3]
        pinky_open = fingers[4]
        
        # A: All fingers curled, thumb stick out close to palm/index side
        if fingers == [1, 0, 0, 0, 0] or fingers == [0, 0, 0, 0, 0]:
            # Refine A vs Fist vs E
            if self._dist(thumb_tip, index_mcp) < 0.1: # Thumb close to index base
               return {'id': 'A', 'name': 'Huruf A', 'speech': 'A', 'fingers': fingers}
        
        # B: 4 fingers up, thumb tucked in
        if fingers == [0, 1, 1, 1, 1]:
            return {'id': 'B', 'name': 'Huruf B', 'speech': 'B', 'fingers': fingers}
            
        # C: All fingers curved (semi-open) - Hard to distinguish from relaxed open palm with simple binary fingers
        # Check C shape: Index tip and Thumb tip close but not touching, fingers curved
        # Simplified C: All fingers slightly curled/open, thumb opposite index
        dist_thumb_index = self._dist(thumb_tip, index_tip)
        if fingers == [1, 1, 1, 1, 1] and dist_thumb_index < 0.2 and dist_thumb_index > 0.05:
             # Check if fingers are not fully straight (C shape) - harder with just binary
             return {'id': 'C', 'name': 'Huruf C', 'speech': 'C', 'fingers': fingers}

        # D: Index up, others curled touching thumb
        if fingers == [0, 1, 0, 0, 0] or fingers == [1, 1, 0, 0, 0]:
            # Distinguished from "Pointing" by thumb position touching middle/ring/pinky tips
            # For simplicity, if standard "Pointing" exists, it might override. Let's make specific check.
            if self._dist(thumb_tip, middle_tip) < 0.1:
                return {'id': 'D', 'name': 'Huruf D', 'speech': 'D', 'fingers': fingers}

        # E: All fingers curled, thumb tucked under or touching tips
        if fingers == [0, 0, 0, 0, 0]:
             # Difference from Fist: Tips touching thumb
             if self._dist(thumb_tip, index_tip) < 0.1 and self._dist(thumb_tip, ring_tip) < 0.1:
                 return {'id': 'E', 'name': 'Huruf E', 'speech': 'E', 'fingers': fingers}

        # F: Index and Thumb touching (circle), others up
        # Usually recognized as OK sign [1, 1, 1, 0, 0] ? Wait, F is Index+Thumb touch, Mid/Ring/Pinky UP.
        # Fingers: [1, 1, 1, 1, 1] but Index+Thumb touching? No, Index curled to touch thumb.
        # My binary logic for OK might be: Thumb=1, Index=0? Or Thumb=1, Index=1 but touching?
        # Let's rely on specific distance
        if mid_open and ring_open and pinky_open:
            if self._dist(thumb_tip, index_tip) < 0.05:
                return {'id': 'F', 'name': 'Huruf F', 'speech': 'F', 'fingers': fingers}
        
        # G: Index and thumb pointing side/parallel, others curled
        # Hard to distinguish rotation without orientation.
        # G is like pointing but thumb follows index.
        
        # H: Index and Middle pointing side together
        # I: Pinky up, others curled
        if fingers == [0, 0, 0, 0, 1]:
            return {'id': 'I', 'name': 'Huruf I', 'speech': 'I', 'fingers': fingers}
            
        # J: Pinky up + motion (ignoring motion, static J often depicted as I + rotation)
        # Use I for now or specific wrist rotation check if possible.
        
        # K: Index up, Middle up+forward, Thumb in between
        # Fingers: [1, 1, 1, 0, 0] roughly.
        # Difference from V/Peace (Index+Mid up): Thumb position.
        if fingers == [1, 1, 1, 0, 0]:
            # If thumb is 'high' (between index and middle bases)
            pass 

        # L: Thumb and Index up
        if fingers == [1, 1, 0, 0, 0]:
             return {'id': 'L', 'name': 'Huruf L', 'speech': 'L', 'fingers': fingers}
             
        # M: 3 fingers folded over thumb (Thumb peeking between pinky/ring or ring/mid)
        # Often looks like Fist but thumb is inside. Hard with binary [0,0,0,0,0]
        
        # N: 2 fingers folded over thumb
        
        # O: All tips touching thumb
        # Like E but more open circle.
        if self._dist(thumb_tip, index_tip) < 0.1 and self._dist(thumb_tip, middle_tip) < 0.1:
            if not index_open and not mid_open and not ring_open and not pinky_open:
                return {'id': 'O', 'name': 'Huruf O', 'speech': 'O', 'fingers': fingers}
                
        # U: Index and Middle up together (touching)
        if fingers == [0, 1, 1, 0, 0]:
            dist_idx_mid = self._dist(index_tip, middle_tip)
            if dist_idx_mid < 0.05:
                 return {'id': 'U', 'name': 'Huruf U', 'speech': 'U', 'fingers': fingers}
            else:
                 # V: Index and Middle separated
                 return {'id': 'V', 'name': 'Huruf V', 'speech': 'V', 'fingers': fingers}
        
        # W: 3 fingers up
        if fingers == [0, 1, 1, 1, 0]:
             return {'id': 'W', 'name': 'Huruf W', 'speech': 'W', 'fingers': fingers}
             
        # Y: Thumb and Pinky out (Hang Loose / Shaka)
        if fingers == [1, 0, 0, 0, 1]:
             return {'id': 'Y', 'name': 'Huruf Y', 'speech': 'Y', 'fingers': fingers}

        return None

    
    def recognize_with_stability(self, fingers, landmarks=None):
        """
        Mengenali gesture dengan pengecekan stabilitas
        Gesture harus stabil selama beberapa frame
        
        Args:
            fingers: List of finger status
            landmarks: Normalized landmarks for ML (optional)
        
        Returns:
            dict: Gesture yang stabil atau None
        """
        current = self.recognize(fingers, landmarks)
        
        if current is None:
            self.last_gesture = None
            self.gesture_hold_count = 0
            return None
        
        # Cek apakah gesture sama dengan sebelumnya
        if self.last_gesture and current['id'] == self.last_gesture['id']:
            self.gesture_hold_count += 1
        else:
            self.last_gesture = current
            self.gesture_hold_count = 1
        
        # Return gesture hanya jika sudah stabil
        if self.gesture_hold_count >= self.hold_threshold:
            self.gesture_hold_count = 0  # Reset untuk gesture berikutnya
            return current
        
        return None
    
    def get_gesture_name(self, fingers):
        """
        Mendapatkan nama gesture langsung
        
        Args:
            fingers: List of finger status
        
        Returns:
            str: Nama gesture
        """
        result = self.recognize(fingers)
        if result:
            return result['name']
        return "Unknown"
    
    def get_finger_description(self, fingers):
        """
        Mendapatkan deskripsi jari yang terangkat
        
        Args:
            fingers: List of finger status
        
        Returns:
            str: Deskripsi jari
        """
        finger_names = ['Jempol', 'Telunjuk', 'Tengah', 'Manis', 'Kelingking']
        raised = []
        
        for i, status in enumerate(fingers):
            if status == 1:
                raised.append(finger_names[i])
        
        if len(raised) == 0:
            return "Semua jari tertutup (Tinju)"
        elif len(raised) == 5:
            return "Semua jari terangkat (Telapak Terbuka)"
        else:
            return "Jari terangkat: " + ", ".join(raised)
    
    def add_custom_gesture(self, gesture_id, name, speech, fingers):
        """
        Menambahkan gesture custom
        
        Args:
            gesture_id: ID unik gesture
            name: Nama gesture
            speech: Teks yang akan diucapkan
            fingers: Konfigurasi jari [thumb, index, middle, ring, pinky]
        """
        self.gestures[gesture_id] = {
            'name': name,
            'speech': speech,
            'fingers': fingers
        }
    
    def save_mapping(self, filepath):
        """
        Menyimpan gesture mapping ke file JSON
        
        Args:
            filepath: Path file untuk menyimpan
        """
        data = {
            'gestures': self.gestures,
            'alphabet': self.alphabet
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            print(f"[INFO] Saved gesture mapping to {filepath}")
        except Exception as e:
            print(f"[ERROR] Failed to save gesture mapping: {e}")
