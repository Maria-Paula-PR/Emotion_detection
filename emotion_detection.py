import cv2
import numpy as np
import os
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Global variables
model = None
emotion_labels = None
face_cascade = None

def load_models():
    global model, emotion_labels, face_cascade
    
    # Load face detection model
    face_cascade_path = 'haarcascade_frontalface_default.xml'
    if not os.path.exists(face_cascade_path):
        # Try to download if not exists
        import urllib.request
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        urllib.request.urlretrieve(url, face_cascade_path)
    
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    
    # Load emotion model and labels
    model_path = 'emotion_model.h5'
    labels_path = 'emotion_labels.json'
    
    if not os.path.exists(model_path) or not os.path.exists(labels_path):
        print("Error: Trained model not found. Please run train_emotion_model.py first.")
        print("Would you like to train the model now? (y/n)")
        if input().strip().lower() == 'y':
            import train_emotion_model
            train_emotion_model.train()
        else:
            print("Exiting...")
            exit(1)
    
    try:
        # Load the trained model
        model = load_model(model_path)
        
        # Load emotion labels
        with open(labels_path, 'r') as f:
            emotion_labels = {int(k): v for k, v in json.load(f).items()}
            
        print("Successfully loaded all models!")
        return True
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def predict_emotion(face_img):
    """Predict emotion from face image."""
    try:
        # Preprocess the face image
        face_img = cv2.resize(face_img, (48, 48))
        face_img = face_img.astype('float32') / 255.0
        face_img = np.expand_dims(face_img, axis=0)
        face_img = np.expand_dims(face_img, axis=-1)
        
        # Make prediction
        predictions = model.predict(face_img)[0]
        max_index = np.argmax(predictions)
        emotion = emotion_labels.get(max_index, "Unknown")
        confidence = predictions[max_index] * 100
        
        return emotion, confidence
    except Exception as e:
        print(f"Error in prediction: {e}")
        return "Error", 0

# Initialize models
if not load_models():
    exit(1)

def detect_emotion(img_path):
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not read image at {img_path}")
        return None
        
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        # Extract face ROI
        face_img = gray[y:y+h, x:x+w]
        
        # Resize to 48x48 (as required by the model)
        face_img = cv2.resize(face_img, (48, 48))
        
        # Prepare image for the model
        img_pixels = image.img_to_array(face_img)
        img_pixels = np.expand_dims(img_pixels, axis=0)
        img_pixels /= 255.0
        
        # Make prediction
        predictions = model.predict(img_pixels)
        
        # Get the emotion with highest probability
        max_index = np.argmax(predictions[0])
        emotion = emotions[max_index]
        confidence = predictions[0][max_index] * 100
        
        # Draw rectangle around face and show emotion
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(img, f"{emotion} ({confidence:.1f}%)", 
                   (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return img

def list_available_images():
    """List available images in the emotion folders."""
    emotion_folders = ['Angry', 'Happy', 'Sad', 'Fear', 'Surprise']
    available_images = {}
    
    print("\nAvailable images:")
    for folder in emotion_folders:
        if os.path.exists(folder):
            images = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if images:
                print(f"\n{folder}:")
                for i, img in enumerate(images[:5]):  # Show first 5 images per folder
                    print(f"  {i+1}. {img}")
                    if i == 4 and len(images) > 5:
                        print(f"  ... and {len(images)-5} more")
                        break
                available_images[folder] = [os.path.join(folder, img) for img in images]
    
    return available_images

def process_image(image_path):
    """Process a single image file."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return
    
    # Detect faces and emotions
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        # Extract face ROI
        face_img = gray[y:y+h, x:x+w]
        
        # Predict emotion
        emotion, confidence = predict_emotion(face_img)
        
        # Draw rectangle around face and show emotion
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        emotion_text = f"{emotion} ({confidence:.1f}%)"
        cv2.putText(img, emotion_text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # Show the result
    cv2.imshow('Emotion Detection - Press any key to close', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def use_webcam():
    """Use webcam for real-time emotion detection."""
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("\nWebcam started. Press 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_img = gray[y:y+h, x:x+w]
            
            # Predict emotion
            emotion, confidence = predict_emotion(face_img)
            
            # Draw rectangle around face and show emotion
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            emotion_text = f"{emotion} ({confidence:.1f}%)"
            cv2.putText(frame, emotion_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        cv2.imshow('Emotion Detection - Press q to quit', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    print("\nEmotion Detection System")
    print("======================")
    
    while True:
        print("\nOptions:")
        print("1. Use webcam")
        print("2. Process an image file")
        print("3. List available images")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            use_webcam()
        elif choice == '2':
            image_path = input("\nEnter the path to the image: ").strip()
            if os.path.exists(image_path):
                process_image(image_path)
            else:
                print("Error: File not found. Please check the path and try again.")
        elif choice == '3':
            list_available_images()
        elif choice == '4':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 4.")

if __name__ == "__main__":
    main()
