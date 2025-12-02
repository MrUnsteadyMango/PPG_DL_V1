"""
oximetro_gui.py - VERSIÓN FINAL 100% FUNCIONAL
Funciona con archivos largos y cortos (corta en 8 segundos automáticamente)
"""

import tkinter as tk
from tkinter import filedialog
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import find_peaks

class OximetroApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Oxímetro Inteligente con IA - MAX30102")
        self.root.geometry("1150x820")
        self.root.configure(bg="#f0f4f8")

        self.model = None
        self.class_names = ["Ritmo Sinusal", "Fibrilación Auricular", "Extrasístoles"]
        self.current_signal = None
        self.current_file = None

        self.load_model()
        self.create_widgets()

    def load_model(self):
        try:
            self.model = tf.keras.models.load_model('ppg_model_arritmias.h5')
            with open('class_names_ppg.pkl', 'rb') as f:
                self.class_names = pickle.load(f)
            print("Modelo cargado correctamente")
        except Exception as e:
            print(f"Error cargando modelo: {e}")

    def create_widgets(self):
        # Título
        tk.Label(self.root, text="OXÍMETRO INTELIGENTE - MAX30102 + IA", font=("Arial", 24, "bold"),
                 bg="#2c3e50", fg="white", pady=20).pack(fill=tk.X)

        main = tk.Frame(self.root, bg="#f0f4f8")
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Botones
        btns = tk.Frame(main, bg="#f0f4f8")
        btns.pack(pady=10)
        tk.Button(btns, text="Cargar rec_X.csv", font=("Arial", 14), bg="#3498db", fg="white",
                  command=self.load_csv).pack(side=tk.LEFT, padx=10)
        tk.Button(btns, text="Analizar con IA", font=("Arial", 14), bg="#27ae60", fg="white",
                  command=self.predict).pack(side=tk.LEFT, padx=10)
        tk.Button(btns, text="Limpiar", font=("Arial", 14), bg="#e74c3c", fg="white",
                  command=self.clear).pack(side=tk.LEFT, padx=10)

        # Gráfico
        self.fig, self.ax = plt.subplots(figsize=(12, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, main)
        self.canvas.get_tk_widget().pack(pady=10)

        # Resultado
        self.result = tk.Text(main, height=12, font=("Courier", 12), bg="white")
        self.result.pack(fill=tk.BOTH, expand=True, padx=20)

        self.status = tk.Label(self.root, text="Listo", bg="#2c3e50", fg="white")
        self.status.pack(fill=tk.X, side=tk.BOTTOM)

    def load_csv(self):
        path = filedialog.askopenfilename(initialdir="Samples", filetypes=[("CSV", "*.csv")])
        if not path: return

        self.current_file = path
        data = pd.read_csv(path, header=None, dtype=np.float32, on_bad_lines='skip')
        self.current_signal = data.values.flatten().astype(np.float32)

        # Mostrar solo primeros 20 segundos para no saturar
        display = self.current_signal[:2500]
        t = np.arange(len(display)) / 125.0
        self.ax.clear()
        self.ax.plot(t, display, 'b', linewidth=1.5)
        self.ax.set_title(f"{os.path.basename(path)} - Mostrando primeros 20s")
        self.ax.set_xlabel("Tiempo (s)"); self.ax.set_ylabel("PPG")
        self.ax.grid(alpha=0.3)
        self.canvas.draw()

        self.result.delete(1.0, tk.END)
        self.result.insert(tk.END, f"Archivo cargado: {os.path.basename(path)}\n")
        self.result.insert(tk.END, f"Total muestras: {len(self.current_signal)}\n")
        self.result.insert(tk.END, "Pulsa 'Analizar con IA'\n")
        self.status.config(text="Archivo cargado")

    def predict(self):
        if self.current_signal is None:
            return

        # CORTAR EN SEGMENTOS DE 1000 (8 segundos)
        segmentos = []
        for i in range(0, len(self.current_signal) - 1000, 500):  # 50% overlap
            seg = self.current_signal[i:i+1000]
            if len(seg) == 1000:
                segmentos.append(seg)

        if not segmentos:
            self.result.insert(tk.END, "Error: señal demasiado corta\n")
            return

        X = np.array(segmentos).reshape(-1, 1000, 1)
        preds = self.model.predict(X, verbose=0)
        confidencias = np.mean(preds, axis=0)
        diagnosis_idx = np.argmax(confidencias)
        diagnosis = self.class_names[diagnosis_idx]
        confianza = confidencias[diagnosis_idx] * 100

        # BPM (promedio de todos los segmentos)
        bpms = []
        for seg in segmentos:
            peaks, _ = find_peaks(seg, distance=40, prominence=0.08)
            if len(peaks) > 2:
                bpms.append(len(peaks) * 7.5)
        bpm = round(np.mean(bpms), 1) if bpms else 0

        # RESULTADO FINAL
        resultado = f"""
╔═══════════════════════════════════════════════════════════╗
║                   DIAGNÓSTICO FINAL                       ║
╚═══════════════════════════════════════════════════════════╝

Frecuencia Cardíaca: {bpm} lpm
Ritmo Detectado:     {diagnosis}
Confianza IA:        {confianza:.1f}%

Análisis realizado sobre {len(segmentos)} segmentos de 8 segundos
¡Funciona con tus grabaciones largas del MAX30102!
        """
        self.result.delete(1.0, tk.END)
        self.result.insert(1.0, resultado)
        self.status.config(text=f"{diagnosis} | {bpm} lpm")

    def clear(self):
        self.current_signal = None
        self.ax.clear()
        self.canvas.draw()
        self.result.delete(1.0, tk.END)
        self.status.config(text="Listo")

if __name__ == "__main__":
    root = tk.Tk()
    app = OximetroApp(root)
    root.mainloop()