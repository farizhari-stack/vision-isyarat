import cv2
import os
import time
import csv
import sys
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.hand_detector import HandDetector

def create_dataset_folders(label_name):
    """Create folders for saving images and data"""
    # Base data directory
    base_dir = os.path.join(os.path.dirname(__file__), 'data')
    dataset_dir = os.path.join(base_dir, 'dataset')
    
    # Specific gesture directory
    label_dir = os.path.join(dataset_dir, label_name)
    
    if not os.path.exists(label_dir):
        os.makedirs(label_dir)
        
    return base_dir, dataset_dir, label_dir

def save_landmark_data(csv_path, label, landmarks):
    """
    Save normalized landmarks to CSV
    Format: label, x0, y0, z0, x1, y1, z1, ...
    """
    if not landmarks:
        return
        
    # Flatten landmarks to a single list of coordinates (x, y per landmark)
    # MediaPipe landmarks have x, y, z. We'll use all 3 for better accuracy if available,
    # or just x, y. HandDetector returns (id, x, y).
    # Let's check HandDetector again. It returns (id, x, y) in pixels.
    # For ML, normalized coordinates (0.0 - 1.0) are BETTER.
    # We might need to access the raw MediaPipe results from the detector if possible
    # or normalize the pixel values by image width/height.
    
    # Re-reading HandDetector source: 
    # get_hand_landmarks returns list of (id, cx, cy) -> Pixels.
    # BUT, we can access detector.results.hand_landmarks for normalized stats.
    
    # Let's rely on pixel values normalized by bounding box or screen for now, 
    # OR simpler: modify HandDetector to expose normalized landmarks? 
    # Or just use the raw results if accessible.
    pass 

def main():
    print("="*50)
    print("  GESTURE DATA IDENTIFICATION & COLLECTION")
    print("="*50)
    
    label_name = input("Enter gesture name (e.g., 'A', 'Peace', 'ThumbsUp'): ").strip()
    if not label_name:
        print("[ERROR] Label name cannot be empty!")
        return
    
    # Create directories
    base_dir, dataset_dir, label_dir = create_dataset_folders(label_name)
    
    # CSV file for landmarks
    csv_path = os.path.join(dataset_dir, 'landmarks.csv')
    
    # Check if CSV exists, if not write header
    write_header = not os.path.exists(csv_path)
    
    if write_header:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header: label, then 21 points * 2 coords (x,y) = 42 columns? OR 63 (x,y,z)?
            # Let's use normalized x, y (42 cols) for simplicity and robustness
            headers = ['label']
            for i in range(21):
                headers.extend([f'x{i}', f'y{i}'])
            writer.writerow(headers)
    
    # Initialize Detector
    detector = HandDetector(max_hands=1, detection_confidence=0.7)
    cap = cv2.VideoCapture(0)
    
    count = 0
    print(f"\n[INFO] Collecting data for '{label_name}'")
    print("Press 'S' to save sample")
    print("Press 'Q' to quit")
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Detect hands
        frame, results = detector.find_hands(frame, draw=True)
        
        # UI Overlay
        cv2.putText(frame, f"Label: {label_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Count: {count}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Press 'S' to SAVE, 'Q' to QUIT", (10, h-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow("Data Collection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save data if hand detected
            if detector.results and detector.results.hand_landmarks:
                # Get the first hand
                hand_landmarks = detector.results.hand_landmarks[0]
                
                # Extract normalized x, y
                # Note: MediaPipe landmarks are already normalized [0,1]
                row = [label_name]
                for lm in hand_landmarks:
                    row.extend([lm.x, lm.y])
                
                # Save to CSV
                with open(csv_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(row)
                
                # Save Image (Optional but good for fallback/verification)
                img_name = f"{int(time.time()*1000)}.jpg"
                cv2.imwrite(os.path.join(label_dir, img_name), frame)
                
                count += 1
                print(f"[SAVED] Sample {count} for {label_name}")
                
            else:
                print("[WARNING] No hand detected! Cannot save.")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Collected {count} samples for '{label_name}'")
    print(f"Data saved to: {label_dir}")
    print(f"Landmarks saved to: {csv_path}")

if __name__ == "__main__":
    main()
