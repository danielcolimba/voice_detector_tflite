import tensorflow as tf
import numpy as np
import librosa
import os

# 1. Configuración - Ajusta los nombres si son distintos
MODEL_PATH = "wasi_detector_v3.tflite"
# El orden DEBE ser el mismo que usaste en el entrenamiento
LABELS = ["Ambiente Normal", "Grito", "Disparo", "Sirena"]

def preprocess_audio(file_path):
    """Carga y prepara el audio para el modelo (16kHz, mono)"""
    wav, _ = librosa.load(file_path, sr=16000)
    # El modelo espera un bloque de audio. 
    # Si el audio es largo, aquí podrías recortar o tomar un segmento.
    return wav.astype(np.float32)

def predict_sound(file_path):
    if not os.path.exists(MODEL_PATH):
        return "❌ Error: No se encuentra el archivo .tflite en esta carpeta."

    # Cargar el intérprete
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    # Detalles de entrada y salida
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Preprocesar el archivo
    audio_data = preprocess_audio(file_path)

    # Nota: Tu modelo 'Wrapper' espera un tensor de forma [None] (un array plano de audio)
    # Pasamos el audio al tensor de entrada
    interpreter.set_tensor(input_details[0]['index'], audio_data)
    
    # Ejecutar inferencia
    interpreter.invoke()

    # Obtener resultados
    output_data = interpreter.get_tensor(output_details[0]['index'])
    probabilities = output_data[0]

    # Mostrar resultados detallados
    print(f"\n--- Resultados para: {os.path.basename(file_path)} ---")
    for i, label in enumerate(LABELS):
        print(f"{label}: {probabilities[i]:.4f}")

    # Obtener la clase con mayor probabilidad
    max_idx = np.argmax(probabilities)
    return f"\n🎯 Predicción final: {LABELS[max_idx]} (Confianza: {probabilities[max_idx]:.2%})"

# --- BLOQUE DE EJECUCIÓN ---
if __name__ == "__main__":
    # Cambia esto por el nombre de un audio que subas a tu Codespace
    test_file = "prueba_grito.wav" 
    
    if os.path.exists(test_file):
        resultado = predict_sound(test_file)
        print(resultado)
    else:
        print(f"⚠️ Por favor, sube un archivo llamado '{test_file}' para probar.")