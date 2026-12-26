import numpy as np
import tensorflow as tf

class TFLiteModelWrapper:
    """Wrapper to make a TFLite model act like a Keras model for prediction."""
    def __init__(self, tflite_path, img_size=(224, 224)):
        self.interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.img_size = img_size
        self.model = None  # Prevents GradCAM from crashing (it will gracefully fail)

    def predict(self, input_tensor, threshold=0.5):
        self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor.astype(np.float32))
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        prob = float(output_data[0][0])
        is_cancer = prob >= threshold
        conf = prob if is_cancer else 1.0 - prob
        return {
            "probability": prob,
            "confidence": conf * 100.0,
            "class": "Cancerous" if is_cancer else "Normal"
        }
