"""
Sign Language Recognition to Speech
===================================
Program untuk mendeteksi bahasa isyarat dari kamera dan mengkonversinya menjadi suara.

Fitur:
- Real-time hand detection menggunakan MediaPipe
- Gesture recognition berdasarkan posisi jari
- Text-to-Speech output

Controls:
- Q: Keluar dari program
- R: Reset gesture terakhir (untuk repeat speech)
- S: Toggle speech on/off
- V: Tampilkan daftar voices
- +/-: Adjust speech rate

Author: AI Assistant
"""

import cv2
import os
import sys
import time
from collections import deque
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.hand_detector import HandDetector
from src.face_detector import FaceDetector
from src.gesture_recognizer import GestureRecognizer
from src.speech_engine import SpeechEngine
from src.particles import ParticleSystem
from utils.helpers import draw_text_with_background, draw_info_panel, calculate_fps, draw_futuristic_hud, draw_neon_rect, draw_neon_text, draw_canvas_path


class SignLanguageApp:
    """
    Main Application Class untuk Sign Language Recognition
    """
    
    def __init__(self):
        """
        Inisialisasi aplikasi
        """
        print("\n" + "="*50)
        print("  SIGN LANGUAGE TO SPEECH RECOGNITION")
        print("="*50)
        print("\nInitializing components...")
        
        # Inisialisasi Hand Detector
        self.detector = HandDetector(
            mode=False,
            max_hands=2, # Enable 2 hands
            detection_confidence=0.7,
            tracking_confidence=0.7
        )
        print("[OK] Hand Detector initialized")
        
        # Inisialisasi Face Detector
        self.face_detector = FaceDetector(detection_confidence=0.5)
        self.frame_count = 0 # For frame skipping
        print("[OK] Face Detector initialized")
        
        # Inisialisasi Gesture Recognizer (Independent for Left and Right to maintain stability state)
        mapping_file = os.path.join(
            os.path.dirname(__file__), 
            'data', 'gestures', 'gesture_mapping.json'
        )
        self.recognizers = {
            "Right": GestureRecognizer(mapping_file),
            "Left": GestureRecognizer(mapping_file)
        }
        print("[OK] Gesture Recognizer initialized (Dual Hand)")
        
        # Inisialisasi Speech Engine
        self.speech = SpeechEngine(rate=150, volume=0.9)
        print("[OK] Speech Engine initialized")
        
        # Particle System
        self.particles = ParticleSystem()
        
        # AIR CANVAS
        self.canvas_points = deque(maxlen=512) # Store drawing points
        self.drawing_mode = False
        self.prev_smooth_point = None # For smoothing
        
        # Sentence Mode Variables
        self.sentence = [] # List of confirmed words
        self.confirm_counter = 0
        self.confirm_threshold = 40 # ~1.5s to confirm a word
        
        # State variables
        self.speech_enabled = False # Default OFF as requested
        self.current_gestures = {} # Store current gesture for 'Right' and 'Left'
        self.prev_time = time.time()
        self.fps = 0
        
        # Text Persistence (Anti-Flicker)
        self.text_persistence = 0
        self.persistence_threshold = 20 # Keep text for ~20 frames after loss
        self.last_stable_gestures = {}
        
        # UI Colors (Neon Style)
        self.colors = {
            'primary': (0, 255, 255),      # Cyan Neon
            'success': (0, 255, 0),         # Green Neon
            'danger': (0, 0, 255),          # Red Neon
            'info': (255, 255, 0),          # Yellow Neon
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'bg': (20, 20, 20)
        }
        
        print("\n[READY] Application ready!")
        print("\nControls:")
        print("  Q - Quit")
        print("  C - Switch Camera")
        print("  X - Clear Sentence")
        print("  Z - Clear Drawing")
        print("  S - Toggle Speech")
        print("\n" + "="*50 + "\n")

    def change_camera(self):
        """
        Ganti ke kamera berikutnya
        """
        current_index = self.camera_index
        next_index = (current_index + 1) % 4  # Cycle 0-3
        
        print(f"[INFO] Switching from camera {current_index} to {next_index}...")
        
        if self.cap:
            self.cap.release()
            
        self.cap = cv2.VideoCapture(next_index, cv2.CAP_DSHOW)
        self.camera_index = next_index
        
        # Reset resolusi setelah switch
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if self.cap.isOpened():
             print(f"[SUCCESS] Connected to camera {next_index}")
        else:
             print(f"[WARNING] Could not connect to camera {next_index}")

    def run(self):
        """
        Main loop aplikasi
        """
        # Coba buka kamera default
        self.camera_index = 0
        self.cap = None
        
        # Cari kamera yang available pertama kali
        for index in range(4):
            print(f"[INFO] Checking camera index {index}...")
            temp_cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if temp_cap.isOpened():
                success, frame = temp_cap.read()
                if success:
                    self.camera_index = index
                    self.cap = temp_cap
                    print(f"[SUCCESS] Using camera index {index}")
                    break
                temp_cap.release()
            
        if self.cap is None or not self.cap.isOpened():
            print("\n" + "!"*50)
            print("[ERROR] TIDAK ADA KAMERA YANG TERDETEKSI!")
            print("!"*50)
            return
        
        # Set resolusi (Turunkan ke 640x480 untuk performa lebih baik)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("\n[INFO] Kamera siap!")
        print("Mode: A-Z Sign Language Recognition (Dual Hand)")
        print("Speech: DISABLED (Default)")
        
        fingers = [0, 0, 0, 0, 0]  # Default finger state
        
        try:
            while True:
                if self.cap is None or not self.cap.isOpened():
                    key = cv2.waitKey(100) & 0xFF
                    if key == ord('c') or key == ord('C'):
                        self.change_camera()
                    elif key == ord('q') or key == ord('Q'):
                        break
                    continue

                # Capture frame
                success, frame = self.cap.read()
                if not success:
                    frame = np.zeros((480, 640, 3), np.uint8)
                    cv2.putText(frame, "Camera Error - Press 'C'", (50, 240), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    # Flip horizontal
                    frame = cv2.flip(frame, 1)
                    
                    # Calculate FPS
                    self.fps, self.prev_time = calculate_fps(self.prev_time)
                    
                    # 1. Face Blurring
                    self.frame_count += 1
                    frame = self.face_detector.blur_faces(frame)
                    
                    # Draw Futuristic HUD
                    frame = draw_futuristic_hud(frame)
                    
                    # DRAW AIR CANVAS
                    frame = draw_canvas_path(frame, self.canvas_points, self.colors['primary'], 4)
                    
                    # 2. Hand Detection
                    frame, results = self.detector.find_hands(frame, draw=True)
                    
                    # Update Particles
                    frame = self.particles.update_and_draw(frame)
                    
                    # --- DUAL HAND SUPPORT LOOP ---
                    detected_hands_count = 0
                    active_hand_labels = []
                    
                    if results and results.hand_landmarks:
                        detected_hands_count = len(results.hand_landmarks)
                        
                        # Loop through ALL detected hands
                        for i in range(detected_hands_count):
                            # Get Handedness
                            handedness = self.detector.get_handedness(i) # "Right" or "Left"
                            active_hand_labels.append(handedness)
                            
                            hand_lms = results.hand_landmarks[i] # Normalized
                            h, w, c = frame.shape
                            
                            # Construct full_pixel_landmarks [id, x, y]
                            full_pixel_landmarks = []
                            for idx, lm in enumerate(hand_lms):
                                cx, cy = int(lm.x * w), int(lm.y * h)
                                full_pixel_landmarks.append([idx, cx, cy])
                                
                            # Calculate Fingers
                            fingers, _ = self.detector.count_fingers(full_pixel_landmarks)
                            
                            # Recognize using INDEPENDENT recognizer
                            recognizer = self.recognizers.get(handedness, self.recognizers['Right'])
                            gesture_info = recognizer.recognize_with_stability(fingers, hand_lms)
                            
                            if gesture_info:
                                self.current_gestures[handedness] = gesture_info
                                gesture_name = gesture_info['name']
                                bbox = self.detector.get_bounding_box(full_pixel_landmarks)
                                x, y, w_box, h_box = bbox if bbox else (0,0,0,0)

                                # Center point
                                cx, cy = x + w_box//2, y + h_box//2
                                
                                # Sentence Logic
                                self.confirm_counter += 1
                                if self.confirm_counter >= self.confirm_threshold:
                                     word = gesture_name.replace("Huruf ", "") # Clean up "Huruf A" -> "A"
                                     if not self.sentence or self.sentence[-1] != word:
                                          self.sentence.append(word)
                                          self.particles.emit(cx, cy, (0, 255, 255), 20)
                                          self.confirm_counter = 0 # Reset after add

                                # Draw Box
                                draw_neon_rect(frame, x, y, w_box, h_box, self.colors['success'], 2)
                                
                            else:
                                # Clear gesture for this hand if not detected
                                self.current_gestures.pop(handedness, None)
                    
                    # If NO hands detected
                    if detected_hands_count == 0:
                        self.confirm_counter = 0
                        self.current_gestures = {}
                            
                    # Draw Sentence Bar (Bottom)
                    sentence_text = " ".join(self.sentence)
                    if sentence_text:
                        draw_text_with_background(frame, f"TEXT: {sentence_text}", (20, frame.shape[0] - 60), 0.7, (0,0,0), (0,255,255)) 
                    
                    # Draw Large Subtitle Text (Combined if multiple)
                    display_text = ""
                    for h_label, g_info in self.current_gestures.items():
                        display_text += f"{h_label}: {g_info['name']}  "
                    
                    if display_text:
                         draw_neon_text(frame, display_text, 20, frame.shape[0] - 120, self.colors['info'], 0.8, 2)
                
                # Update UI elements
                self._draw_ui(frame, fingers, self.current_gestures)
                
                # Show Camera Index
                cv2.putText(frame, f"Cam: {self.camera_index} (C:Switch)", (10, frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

                cv2.imshow('Sign Language AI - JARVIS MODE', frame)
                
                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key):
                    break
                
                if key == ord('c') or key == ord('C'):
                    self.change_camera()
                elif key == ord('x') or key == ord('X'):
                    self.sentence = [] # Clear sentence
                elif key == ord('z') or key == ord('Z'):
                    self.canvas_points = deque(maxlen=512) # Clear Canvas
        
        finally:
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            self.speech.stop()
            print("\n[INFO] Aplikasi ditutup.")
    
    def _draw_ui(self, frame, fingers, current_gestures_dict):
        """
        Menggambar UI overlay
        """
        h, w = frame.shape[:2]
        
        # Info panel di kiri atas
        info = {
            'FPS': self.fps,
            'Speech': 'ON' if self.speech_enabled else 'OFF',
            'Hands': len(current_gestures_dict)
        }
        
        draw_info_panel(frame, info)
        
        # Title bar
        title = "SIGN TO SPEECH (A-Z)"
        title_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        title_x = (w - title_size[0]) // 2
        draw_text_with_background(
            frame, title, (title_x, 30),
            font_scale=0.6, color=self.colors['primary'],
            bg_color=self.colors['bg'], thickness=2
        )
    
    def _handle_key(self, key):
        """
        Handle keyboard input
        """
        if key == ord('q') or key == ord('Q'):
            return False
        
        elif key == ord('r') or key == ord('R'):
            self.speech.reset_last_spoken()
            self.current_gestures = {}
            print("[INFO] Gesture reset")
        
        elif key == ord('s') or key == ord('S'):
            self.speech_enabled = not self.speech_enabled
            status = "ON" if self.speech_enabled else "OFF"
            print(f"[INFO] Speech: {status}")
        
        elif key == ord('v') or key == ord('V'):
            self.speech.list_voices()
        
        elif key == ord('+') or key == ord('='):
            new_rate = min(300, self.speech.rate + 10)
            self.speech.set_rate(new_rate)
            print(f"[INFO] Speech rate: {new_rate}")
        
        elif key == ord('-') or key == ord('_'):
            new_rate = max(50, self.speech.rate - 10)
            self.speech.set_rate(new_rate)
            print(f"[INFO] Speech rate: {new_rate}")
        
        return True


def main():
    """
    Entry point
    """
    try:
        app = SignLanguageApp()
        app.run()
    except KeyboardInterrupt:
        print("\n[INFO] Program dihentikan oleh user.")
    except Exception as e:
        print(f"\n[ERROR] Terjadi kesalahan: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
