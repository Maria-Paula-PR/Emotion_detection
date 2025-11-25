import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def load_dataset():
    # Define emotion labels and their corresponding folder names
    emotions = {
        'Angry': 0,
        'Fear': 1,
        'Happy': 2,
        'Sad': 3,
        'Surprise': 4
    }
    
    X = []  # Images
    y = []  # Labels
    
    # Load images from each folder
    for emotion, label in emotions.items():
        folder_path = os.path.join(os.path.dirname(__file__), emotion)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder '{emotion}' not found. Skipping...")
            continue
            
        print(f"Loading {emotion} images...")
        count = 0
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                try:
                    # Read and preprocess image
                    img_path = os.path.join(folder_path, filename)
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    img = cv2.resize(img, (48, 48))  # Resize to match model input
                    img = img.astype('float32') / 255.0  # Normalize
                    
                    X.append(img)
                    y.append(label)
                    count += 1
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        print(f"Loaded {count} {emotion} images")
    
    if not X:
        raise ValueError("No images found in the emotion folders!")
    
    # Convert to numpy arrays
    X = np.array(X).reshape(-1, 48, 48, 1)
    y = to_categorical(y, num_classes=len(emotions))
    
    return X, y, len(emotions)


def create_model(input_shape, num_classes):
    model = Sequential([
        # -----------------------------
        # Bloque 1 (más grande)
        # -----------------------------
        Conv2D(64, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        # 64 filtros para captar muchas características al inicio
        MaxPooling2D(pool_size=(2, 2)),
        # Se reduce el tamaño espacial a la mitad

        # -----------------------------
        # Bloque 2 (más pequeño)
        # -----------------------------
        Conv2D(48, (3, 3), activation='relu', padding='same'),
        # 48 filtros → empezamos a reducir capacidad
        MaxPooling2D(pool_size=(2, 2)),

        # -----------------------------
        # Bloque 3 (más pequeño aún)
        # -----------------------------
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        # 32 filtros → embudo más delgado
        MaxPooling2D(pool_size=(2, 2)),

        Dropout(0.25),  # Evita sobreajuste

        # -----------------------------
        # Capa densa final
        # -----------------------------
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),  # Evita sobreajuste en la parte más pesada

        # -----------------------------
        # Capa de salida
        # -----------------------------
        Dense(num_classes, activation='softmax')
    ])

    # Compilación del modelo
    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(learning_rate=0.0003),
        # lr más alto → aprende más rápido con arquitectura más simple
        metrics=['accuracy']
    )

    return model


def train():
    print("Loading dataset...")
    X, y, num_classes = load_dataset()
    
    # Split into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\nDataset summary:")
    print(f"- Training samples: {len(X_train)}")
    print(f"- Validation samples: {len(X_val)}")
    print(f"- Number of classes: {num_classes}")
    
    # Create and train model
    print("\nCreating model...")
    model = create_model((48, 48, 1), num_classes)
    model.summary()
    
    print("\nTraining model... (This may take a while)")
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=20,
        verbose=1,
        validation_data=(X_val, y_val)
    )
    
    # Save the model
    model.save('emotion_model.h5')
    print("\nModel saved as 'emotion_model.h5'")
    
    # Save the emotion labels
    import json
    emotion_labels = {i: emotion for emotion, i in {
        'Angry': 0,
        'Fear': 1,
        'Happy': 2,
        'Sad': 3,
        'Surprise': 4
    }.items()}
    
    with open('emotion_labels.json', 'w') as f:
        json.dump(emotion_labels, f)
    
    print("Training complete!")
    return history

if __name__ == "__main__":
    train()