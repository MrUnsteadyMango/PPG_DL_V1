"""
Predicción rápida por consola de señales PPG (MAX30102)
Uso: python predict_ppg.py Samples/rec_51.csv
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import tensorflow as tf
import pickle

# Cargar modelo y clases
print("Cargando modelo de arritmias PPG...")
model = tf.keras.models.load_model('ppg_model_arritmias.h5')

with open('class_names_ppg.pkl', 'rb') as f:
    class_names = pickle.load(f)

print("Modelo cargado correctamente")
print(f"Clases detectadas: {class_names}\n")

def predict_ppg(ruta_csv):
    if not os.path.exists(ruta_csv):
        print(f"Error: Archivo no encontrado → {ruta_csv}")
        return

    # Leer señal
    ppg = pd.read_csv(ruta_csv, header=None).values.flatten()
    
    if len(ppg) != 1000:
        print(f"Advertencia: Se esperaban 1000 muestras, se encontraron {len(ppg)}")
    
    # Calcular BPM
    peaks, _ = find_peaks(ppg, distance=40, prominence=0.08)
    bpm = round(len(peaks) * 7.5, 1)  # 60 / 8 segundos = 7.5

    # Predecir con IA
    signal = ppg.reshape(1, 1000, 1)
    prediccion = model.predict(signal, verbose=0)[0]
    idx = np.argmax(prediccion)
    diagnostico = class_names[idx]
    confianza = prediccion[idx] * 100

    # Mostrar resultado bonito (igual que en la papa)
    print("=" * 65)
    print("           DIAGNÓSTICO CARDÍACO - PPG (MAX30102)           ")
    print("=" * 65)
    print(f"\nArchivo: {os.path.basename(ruta_csv)}")
    print(f"Frecuencia cardíaca: {bpm} lpm")
    print(f"Ritmo detectado:     {diagnostico}")
    print(f"Confianza IA:        {confianza:.2f}%\n")
    print("Probabilidades por clase:")
    print("-" * 65)
    
    for i, nombre in enumerate(class_names):
        prob = prediccion[i] * 100
        barra = "█" * int(prob / 2)
        print(f"{nombre:25s}: {prob:6.2f}%  {barra}")

    print("\n" + "=" * 65)
    print("¡Análisis completado con éxito!\n")


# === USO DESDE CONSOLA ===
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso correcto:")
        print("   python predict_ppg.py Samples/rec_51.csv")
        print("\nEjemplos:")
        print("   python predict_ppg.py Samples/rec_1.csv")
        print("   python predict_ppg.py Samples/rec_127.csv")
        sys.exit(1)

    archivo = sys.argv[1]
    predict_ppg(archivo)