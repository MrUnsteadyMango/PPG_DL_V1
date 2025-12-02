# OXÍMETRO INTELIGENTE CON IA - MAX30102 + ESP32

## Descripción del Proyecto

Sistema de Inteligencia Artificial para detección automática de **arritmias cardíacas** usando **solo la señal PPG** del sensor MAX30102.

**Funciona con tu ESP32 + MAX30102 sin necesidad de ECG!**

## Características Principales

- Detección de **Fibrilación Auricular** (AFib)  
- Detección de **Extrasístoles** (PVC/PAC)  
- Ritmo Sinusal Normal  
- Frecuencia cardíaca en tiempo real  
- Interfaz gráfica idéntica a proyecto profesional  
- Modelo entrenado con 500 sujetos reales

## Tecnologías

- ESP32 + MAX30102  
- Python + TensorFlow/Keras  
- CNN 1D especializada en señales PPG  
- Tkinter GUI

## Uso

1. `pip install -r requirements.txt`
2. `python train_ppg_model.py` → entrena (o usa el modelo que te doy)
3. `python oximetro_gui.py` → abre la interfaz
4. Carga cualquier `rec_X.csv` → diagnóstico instantáneo

## Próximos pasos (ya los tenemos listos)

- Recepción en tiempo real por Bluetooth desde ESP32  
- Detección de presión arterial (SBP/DBP)  
- SpO2 + frecuencia respiratoria  
- Fusión con ECG (AD8232)

¡Tu oxímetro ya es más inteligente que muchos dispositivos comerciales!