import os
import sys
import numpy as np

# Compatibilité Keras 2 / Keras 3
try:
    import tf_keras as keras
    from tf_keras.preprocessing import image
except ImportError:
    import tensorflow.keras as keras
    from tensorflow.keras.preprocessing import image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = (224, 224)
MODEL_PATH = os.path.join(BASE_DIR, 'plant_disease_model_optimized.h5')
TRAIN_DIR = os.path.join(BASE_DIR, 'Train')

print(f"Chargement du modèle : {MODEL_PATH}...")
model = keras.models.load_model(MODEL_PATH)

# Classes déduites du dossier Train (ou Test)
class_dir = TRAIN_DIR if os.path.exists(TRAIN_DIR) else os.path.join(BASE_DIR, 'Test')
class_indices = {idx: class_name for idx, class_name in enumerate(sorted(os.listdir(class_dir)))}

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = class_indices[np.argmax(prediction)]
    confidence = float(np.max(prediction))
    return predicted_class, confidence

if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_path = sys.argv[1]
    else:
        test_path = os.path.join(BASE_DIR, 'image_test.JPG')
        if not os.path.exists(test_path):
            test_dir = os.path.join(BASE_DIR, 'Test')
            for root, _, files in os.walk(test_dir):
                for f in files:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                        test_path = os.path.join(root, f)
                        break
                if os.path.exists(test_path):
                    break

    print(f"Test sur l'image : {test_path}")
    predicted_class, confidence = predict_image(test_path)
    print(f"\n==============================")
    print(f"Résultat du test :")
    print(f"Classe prédite : {predicted_class}")
    print(f"Confiance      : {confidence * 100:.2f} %")
    print(f"==============================")


