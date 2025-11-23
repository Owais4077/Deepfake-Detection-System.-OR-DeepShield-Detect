import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def build_model(input_shape=(128, 128, 3)):
    """
    Builds a simple CNN model for image classification.
    """
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')  # Sigmoid for binary classification
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def train_model(data_dir, model_save_path='models/cnn_model.h5', epochs=10):
    """
    Trains the CNN model.
    
    Args:
        data_dir: The directory containing 'real' and 'fake' subdirectories with images.
        model_save_path: Path to save the trained model.
        epochs: Number of epochs to train for.
    """
    if not os.path.exists(os.path.join(data_dir, 'real')) or not os.path.exists(os.path.join(data_dir, 'fake')):
        print("Data directories not found. Please create 'real' and 'fake' subdirectories in the data directory and add images.")
        return

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2  # Use 20% of data for validation
    )

    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        subset='training'
    )

    validation_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        subset='validation'
    )

    model = build_model()
    
    # Check if there is any data to train on
    if train_generator.n == 0:
        print("No training data found. Please add images to the 'real' and 'fake' directories.")
        return

    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // validation_generator.batch_size,
        epochs=epochs
    )

    model.save(model_save_path)
    print(f"Model trained and saved to {model_save_path}")
    return history

def predict_image(image_path, model_path='models/cnn_model.h5'):
    """
    Predicts if an image is real or fake.
    """
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        return None

    from tensorflow.keras.preprocessing import image
    import numpy as np

    try:
        model = tf.keras.models.load_model(model_path)
        img = image.load_img(image_path, target_size=(128, 128))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array)
        return prediction[0][0]
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return None

if __name__ == '__main__':
    # Example usage:
    # First, train the model (this will fail if there is no data)
    train_model('data')

    # Then, you can use the predict function on a new image
    # For example:
    # prediction = predict_image('path/to/your/image.jpg')
    # if prediction is not None:
    #     if prediction > 0.5:
    #         print("The image is likely FAKE.")
    #     else:
    #         print("The image is likely REAL.")
    pass
