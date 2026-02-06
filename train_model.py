import csv
import os
import pickle
import numpy as np
import sys

# Try to import scikit-learn
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
except ImportError:
    print("[ERROR] scikit-learn is not installed.")
    print("Please run: pip install scikit-learn")
    sys.exit(1)

def train_model():
    print("="*50)
    print("  GESTURE MODEL TRAINING")
    print("="*50)
    
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'data', 'dataset', 'landmarks.csv')
    model_dir = os.path.join(base_dir, 'models')
    model_path = os.path.join(model_dir, 'gesture_classifier.pkl')
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found at {dataset_path}")
        print("Please run 'data_collection.py' first to collect data.")
        return

    # Load Data
    print("[INFO] Loading dataset...")
    X = []
    y = []
    
    try:
        with open(dataset_path, 'r') as f:
            reader = csv.reader(f)
            header = next(reader) # Skip header
            
            for row in reader:
                if not row: continue
                label = row[0]
                # Convert string coords to float
                coords = [float(val) for val in row[1:]]
                
                X.append(coords)
                y.append(label)
                
    except Exception as e:
        print(f"[ERROR] Failed to read dataset: {e}")
        return

    if len(X) == 0:
        print("[ERROR] Dataset is empty.")
        return

    print(f"[INFO] Loaded {len(X)} samples.")
    print(f"[INFO] Labels found: {set(y)}")
    
    # Convert to numpy arrays
    X = np.array(X)
    y = np.array(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Model
    print("[INFO] Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"[SUCCESS] Model Accuracy: {accuracy*100:.2f}%")
    
    # Save Model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"[INFO] Model saved to {model_path}")
    print("\nYou can now run 'main.py' to test the gesture recognition.")

if __name__ == "__main__":
    train_model()
