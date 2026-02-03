# 📸 AI Image Caption Generator

A Deep Learning-based web application that automatically generates descriptive captions for images using **EfficientNetB7** and **LSTM**. Built with **Streamlit** and **TensorFlow**.

![App Demo] (<img width="1913" height="914" alt="Screenshot 2026-02-03 145041" src="https://github.com/user-attachments/assets/e329912f-10a6-4f03-ac11-669428f66753" />)


---

## 📌 Overview
This project combines **Computer Vision** and **Natural Language Processing (NLP)** to create an image captioning system. It takes an image as input and produces a fluent textual description of its content.

* **Encoder:** Uses **EfficientNetB7** (pre-trained on ImageNet) to extract high-level image features.
* **Decoder:** Uses an **LSTM** network to process features and generate sequential text (captions).
* **Interface:** A simple, interactive web UI built with Streamlit.

## 🚀 Features
* 📤 **Easy Upload:** Support for JPG, PNG, and JPEG formats (Drag & Drop).
* 🧠 **Smart Analysis:** Utilizes state-of-the-art EfficientNetB7 architecture.
* 📝 **Instant Captions:** Generates natural language descriptions in seconds.
* 💻 **Responsive UI:** Clean and simple interface using Streamlit.

---

## 🛠️ Tech Stack
* **Python 3.10**
* **Streamlit** (Frontend)
* **TensorFlow / Keras** (Deep Learning)
* **NumPy** (Data manipulation)
* **Pillow (PIL)** (Image processing)

---

## 📂 Project Structure

```bash
├── app.py               # Main application script
├── model1.keras         # Trained Captioning Model (Must be present locally)
├── tokenizer.pkl        # Tokenizer object for text decoding
├── screenshot.png       # App screenshot for documentation
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
