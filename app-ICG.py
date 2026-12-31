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
    caption_model = load_model('model.keras', compile=False)
    with open('tokenizer.pkl', 'rb') as f:
        tok = pickle.load(f)
    return vgg, caption_model, tok

vgg_model, model, tokenizer = load_all_models()
index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}

# Model ke dono input ka shape padho
shapes = [tuple(inp.shape) for inp in model.inputs]
image_first = shapes[0][-1] == 4096
max_len = shapes[1][-1] if image_first else shapes[0][-1]

st.title("Image Caption Generator")
st.markdown("Upload an image, and this app will generate a caption for it using a trained LSTM model.")

with st.expander("Model ki jaankari (error aaye to iski photo bhejna)"):
    st.write("Input shapes:", shapes)
    st.write("Image pehle hai:", image_first)
    st.write("Caption lambai:", max_len)

uploaded_image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

def predict_caption(image_features):
    image_features = np.reshape(image_features, (1, 4096)).astype("float32")
    caption = "startseq"
    for _ in range(max_len):
        sequence = tokenizer.texts_to_sequences([caption])[0]
        sequence = pad_sequences([sequence], maxlen=max_len)
        if image_first:
            yhat = model([image_features, sequence], training=False).numpy()
        else:
            yhat = model([sequence, image_features], training=False).numpy()
        predicted_word = index_to_word.get(int(np.argmax(yhat)))
        if predicted_word is None or predicted_word == "endseq":
            break
        caption += " " + predicted_word
    return caption.replace("startseq", "").replace("endseq", "").strip()

if uploaded_image is not None:
    with st.spinner("Generating caption..."):
        image = load_img(uploaded_image, target_size=(224, 224))
        image_arr = preprocess_input(np.expand_dims(img_to_array(image), axis=0))
        image_features = vgg_model(image_arr, training=False).numpy()
        generated_caption = predict_caption(image_features)

        st.subheader("Generated Caption:")
        st.success(generated_caption if generated_caption else "Caption khaali aaya")

        if generated_caption:
            try:
                gTTS(generated_caption, lang='en').save("predicted_caption.mp3")
                st.audio("predicted_caption.mp3", format='audio/mp3')
            except Exception:
                st.warning("Audio playback unavailable (check internet connection).")

        st.subheader("Uploaded Image")
        st.image(uploaded_image, use_container_width=True)
