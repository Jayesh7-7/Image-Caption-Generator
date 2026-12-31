# Image Caption Generation 🖼️

This project demonstrates an end-to-end system for generating captions for images. The pipeline involves:
- Using the **VGG16** model for feature extraction.
- Building and training a **combination of LSTM and a neural network** for generating captions.
- Evaluating the model's performance using the **ROUGE score**.
- Converting the generated captions to speech using the **gTTS** library.
- Developing a user-friendly **frontend with Streamlit** for interacting with the model.

---

## Features ✨
- Extract high-level features from images using the pre-trained VGG16 model.
- Generate natural language descriptions for images using an LSTM + NN architecture.
- Assess the accuracy and fluency of generated captions using the ROUGE evaluation metric.
- Enable audio playback of the generated captions via gTTS.
- Provide a web-based interface for seamless interaction using Streamlit.

---

## Dataset 📊
This project uses the **Flickr8k dataset**, which contains 8,000 images with five captions each, available on [Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k).

---

## Installation 🛠️

### Requirements 📋
Make sure you have the following dependencies installed:
- Python 3.8+
- TensorFlow / Keras
- NumPy
- Pillow
- gTTS
- Streamlit

### Setup ⚙️
1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Download the VGG16 weights (pre-trained on ImageNet). TensorFlow/Keras will download these automatically during initialization.

---

## Project Structure 📂
Below is the list of files included in this repository:

- **`app.py`**: A Streamlit-based web application for generating captions and converting them to speech.
- **`model.keras`** (or `model.h5`): The pre-trained model file used for caption generation.
- **`tokenizer.pkl`**: The tokenizer object serialized for preprocessing and decoding captions.
- **`requirements.txt`**: List of dependencies required for running the project.

---

## Usage 🚀

### Launching the Streamlit Application
Run the following command to launch the frontend application:
```bash
streamlit run app.py
```
This opens the application in your default web browser, allowing you to:
- Upload images.
- View the generated captions.
- Listen to the audio playback of the captions.

---

## Project Architecture
1. **Feature Extraction**: Pre-trained VGG16 is used to extract feature vectors from images.
2. **Caption Generation**: The LSTM network handles sequential data to generate a coherent sequence of words, combined with dense layers to improve accuracy.
3. **Caption Evaluation**: ROUGE score evaluates the overlap between generated and reference captions.
4. **Caption-to-Speech**: gTTS converts generated text captions into audio.
5. **Frontend Interface**: Streamlit provides an intuitive web interface for interacting with the model.

---

## Acknowledgements 🙌
- [VGG16](https://arxiv.org/abs/1409.1556) - Visual Geometry Group
- [ROUGE Score](https://en.wikipedia.org/wiki/ROUGE_(metric)) - Recall-Oriented Understudy for Gisting Evaluation
- [gTTS](https://gtts.readthedocs.io/) - Google Text-to-Speech library
- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)
