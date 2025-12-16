import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
import os
import zipfile
import urllib.request
import warnings
warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
DATASET_PATH = 'UCI HAR Dataset' # Adjust this path if the folder is elsewhere
TIME_STEPS = 128
N_FEATURES = 9
N_CLASSES = 6
EPOCHS = 20  # Start low, increase if loss is still decreasing
BATCH_SIZE = 64

# Activity labels mapping (from 1 to 6)
LABELS = {
    1: 'WALKING', 2: 'WALKING_UPSTAIRS', 3: 'WALKING_DOWNSTAIRS',
    4: 'SITTING', 5: 'STANDING', 6: 'LAYING'
}

# --- 2. DATASET DOWNLOAD AND EXTRACTION ---

def download_and_extract_dataset():
    """Downloads and extracts the UCI HAR Dataset if not present."""
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
    zip_filename = "UCI_HAR_Dataset.zip"
    
    if not os.path.exists(DATASET_PATH):
        print("Dataset not found. Downloading UCI HAR Dataset...")
        try:
            urllib.request.urlretrieve(dataset_url, zip_filename)
            print("Download completed. Extracting dataset...")
            
            with zipfile.ZipFile(zip_filename, 'r') as zip_ref:
                zip_ref.extractall('.')
            
            # Clean up the zip file
            os.remove(zip_filename)
            print("Dataset extracted successfully!")
            
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please manually download the dataset from:")
            print("https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones")
            return False
    else:
        print("Dataset already exists!")
    return True

# --- 3. DATA LOADING UTILITY ---

# Function to load a single time-series file (e.g., body_acc_x_train.txt)
def load_signal_file(filepath):
    """Loads a single signal file into a NumPy array."""
    # Read the text file, dealing with text files' syntax
    with open(filepath, 'r') as file:
        data = [
            np.array(row.split(), dtype=np.float32)
            for row in file.readlines()
        ]
    return np.array(data)

# Function to load all 9 signal files for X_train or X_test
def load_X_signals(folder_path, data_type):
    """Loads all 9 inertial signals and stacks them into the (Samples, TimeSteps, Features) shape."""
    
    # List of 9 signal files
    SIGNALS = [
        "body_acc_x_", "body_acc_y_", "body_acc_z_",
        "body_gyro_x_", "body_gyro_y_", "body_gyro_z_",
        "total_acc_x_", "total_acc_y_", "total_acc_z_"
    ]
    
    X_signals = []
    
    # Construct paths and load each signal
    for signal_name in SIGNALS:
        path = os.path.join(folder_path, 'Inertial Signals', f'{signal_name}{data_type}.txt')
        signal_data = load_signal_file(path)
        X_signals.append(signal_data)
    
    # Stack the signals. The resulting shape is (9, Samples, TimeSteps).
    X = np.stack(X_signals, axis=0)
    
    # Transpose to get the desired Keras/TensorFlow input shape: (Samples, TimeSteps, Features)
    X = np.transpose(X, (1, 2, 0)) 
    
    return X

# Function to load the label file (y_train/y_test)
def load_Y_labels(filepath):
    """Loads the activity labels and converts them for classification."""
    y = np.loadtxt(filepath, dtype=np.int32)
    # The labels are 1-based (1 to 6). Convert them to 0-based (0 to 5) for to_categorical.
    y = y - 1 
    
    # One-Hot Encode the labels for the softmax output layer
    y = to_categorical(y, num_classes=N_CLASSES)
    return y

# --- 3. MAIN LOADING FUNCTION ---

def load_dataset(dataset_path):
    """Loads all train and test data."""
    print("Loading data...")
    base_path = os.path.join(dataset_path)

    # Training Data
    train_path = os.path.join(base_path, 'train')
    X_train = load_X_signals(train_path, 'train')
    y_train = load_Y_labels(os.path.join(train_path, 'y_train.txt'))

    # Test Data
    test_path = os.path.join(base_path, 'test')
    X_test = load_X_signals(test_path, 'test')
    y_test = load_Y_labels(os.path.join(test_path, 'y_test.txt'))
    
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    
    return X_train, y_train, X_test, y_test

# --- 4. HYBRID CNN-LSTM MODEL DEFINITION ---

def build_cnn_lstm_model(input_shape, n_classes):
    """Creates the Hybrid CNN-LSTM model."""
    model = Sequential([
        # CNN Part: Feature Extraction
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        Conv1D(filters=128, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),

        # LSTM Part: Temporal Feature Learning
        # The output from the last pooling layer is fed as a sequence to the LSTM
        LSTM(units=128, return_sequences=False),
        Dropout(0.5),

        # Dense/Classification Part
        Dense(units=64, activation='relu'),
        Dense(n_classes, activation='softmax')
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# --- 5. EXECUTION ---

if __name__ == '__main__':
    
    # Download and extract dataset if needed
    if not download_and_extract_dataset():
        print("Failed to download dataset. Exiting...")
        exit()
    
    # Load Data
    try:
        X_train, y_train, X_test, y_test = load_dataset(DATASET_PATH)
    except FileNotFoundError as e:
        print(f"\n--- ERROR: Dataset not found ---")
        print(f"Error: {e}")
        print(f"Please ensure the '{DATASET_PATH}' folder exists in the current directory.")
        exit()
    except Exception as e:
        print(f"\n--- ERROR: Failed to load dataset ---")
        print(f"Error: {e}")
        exit()

    # Build Model
    model = build_cnn_lstm_model(
        input_shape=(TIME_STEPS, N_FEATURES),
        n_classes=N_CLASSES
    )
    print("\n--- Model Summary ---")
    model.summary()

    # Define Callback for Early Stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True
    )

    # Train Model
    print("\n--- Starting Model Training ---")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping],
        verbose=1
    )

    # Evaluate Model
    print("\n--- Evaluating Final Model Performance ---")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Final Test Loss: {loss:.4f}")
    print(f"Final Test Accuracy: {accuracy*100:.2f}%")

    # Generate Detailed Classification Report
    y_pred_one_hot = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_one_hot, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Map integer labels back to activity names
    target_names = list(LABELS.values())
    
    print("\n--- Classification Report ---")
    print(classification_report(y_true_classes, y_pred_classes, target_names=target_names))

    # Optional: Plot Training History
    try:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Could not display plots: {e}")
        print("Training completed successfully, but plotting failed.")