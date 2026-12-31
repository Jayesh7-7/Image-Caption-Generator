import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from gtts import gTTS

st.set_page_config(page_title="Caption Generator App", page_icon="📷")

@st.cache_resource
def load_all_models():
    base_vgg = VGG16()
    vgg = Model(inputs=base_vgg.input, outputs=base_vgg.layers[-2].output)
    try:
        caption_model = load_model('model.keras')
    except Exception:
        caption_model = load_model('model.h5')
    with open('tokenizer.pkl', 'rb') as f:
        tok = pickle.load(f)
    return vgg, caption_model, tok

vgg_model, model, tokenizer = load_all_models()
index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}

st.title("Image Caption Generator")
st.markdown("Upload an image, and this app will generate a caption for it using a trained LSTM model.")

uploaded_image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

def predict_caption(model, image_features, max_caption_length=35):
    image_features = np.reshape(image_features, (1, 4096)).astype("float32")
    # Model ke pehle input ka shape dekh ke order tay karo
    first_shape = model.inputs[0].shape
    image_first = len(first_shape) == 2 and first_shape[-1] == 4096

    caption = "startseq"
    for _ in range(max_caption_length):
        sequence = tokenizer.texts_to_sequences([caption])[0]
        sequence = pad_sequences([sequence], maxlen=max_caption_length)
        if image_first:
            yhat = model([image_features, sequence], training=False).numpy()
        else:
            yhat = model([sequence, image_features], training=False).numpy()
        predicted_index = np.argmax(yhat)
        predicted_word = index_to_word.get(predicted_index)

        if predicted_word is None or predicted_word == "endseq":
            break
        caption += " " + predicted_word
    return caption

if uploaded_image is not None:
    with st.spinner("Generating caption..."):
        image = load_img(uploaded_image, target_size=(224, 224))
        image_arr = img_to_array(image)
        image_arr = np.expand_dims(image_arr, axis=0)
        image_arr = preprocess_input(image_arr)

        image_features = vgg_model(image_arr, training=False).numpy()
        generated_caption = predict_caption(model, image_features, max_caption_length=35)
        generated_caption = generated_caption.replace("startseq", "").replace("endseq", "").strip()

        st.subheader("Generated Caption:")
        st.success(generated_caption)

        if generated_caption:
            try:
                tts = gTTS(generated_caption, lang='en')
                audio_path = "predicted_caption.mp3"
                tts.save(audio_path)
                st.audio(audio_path, format='audio/mp3')
            except Exception:
                st.warning("Audio playback unavailable (check internet connection).")

        st.subheader("Uploaded Image")
        st.image(uploaded_image, use_container_width=True)
