import streamlit as st
import numpy as np
import pickle
from PIL import Image
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.efficientnet import EfficientNetB7, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------------------------------------------------
# 1. Configuration (Matches your Notebooks)
# -------------------------------------------------------------------------
MAX_LEN = 35  # Defined in your Description_preprocessing.ipynb
IMAGE_SIZE = (600, 600) # Defined in your Image-preprocessing.ipynb

# -------------------------------------------------------------------------
# 2. Load Resources
# -------------------------------------------------------------------------
@st.cache_resource
def load_resources():
    # 1. Load the Caption Model
    try:
        model = load_model('model1.keras')
    except:
        st.error("Could not find 'model1.keras'. Please check the file name.")
        return None, None, None

    # 2. Load the Tokenizer
    try:
        with open('tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)
    except:
        st.error("Could not find 'tokenizer.pkl'. Please check the file name.")
        return None, None, None

    # 3. Load Feature Extractor (EfficientNetB7)
    # This must match exactly how you extracted features in the notebook
    feature_extractor = EfficientNetB7(weights="imagenet", include_top=False, pooling="avg")
    
    return model, tokenizer, feature_extractor

# -------------------------------------------------------------------------
# 3. Helper Functions
# -------------------------------------------------------------------------

def idx_to_word(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def extract_features(image, model):
    # Resize to 600x600 (EfficientNetB7 standard for your project)
    image = image.resize(IMAGE_SIZE)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image) # EfficientNet specific preprocessing
    feature = model.predict(image, verbose=0)
    return feature

def predict_caption(model, tokenizer, feature_extractor, image):
    # 1. Get image features
    features = extract_features(image, feature_extractor)
    
    # 2. Generate Caption
    in_text = '<startseq>'
    
    for i in range(MAX_LEN):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=MAX_LEN, padding='post')
        
        yhat = model.predict([features, sequence], verbose=0)
        yhat = np.argmax(yhat)
        
        word = idx_to_word(yhat, tokenizer)
        
        if word is None:
            break
            
        in_text += ' ' + word
        
        if word == 'endseq':
            break
            
    # Remove start and end tags for final display
    final_caption = in_text.replace('<startseq>', '').replace('startseq', '').replace('<endseq>', '').replace('endseq', '').strip()
    return final_caption

# -------------------------------------------------------------------------
# 4. Main App
# -------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Image Captioning", layout="wide")
    
    st.title("🤖 AI Image Caption Generator")
    st.markdown("This app uses **EfficientNetB7** and **LSTM** to describe images.")

    # Load resources once
    model, tokenizer, feature_extractor = load_resources()

    # Sidebar for upload
    st.sidebar.title("Upload Image")
    uploaded_image = st.sidebar.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_image is not None and model is not None:
        # Display Image
        image = Image.open(uploaded_image)
        st.sidebar.image(image, caption="Uploaded Image", use_container_width=True)
        
        st.sidebar.write("---")
        
        if st.sidebar.button("Generate Caption"):
            with st.spinner("Analyzing image features..."):
                caption = predict_caption(model, tokenizer, feature_extractor, image)
            
            # Display Result nicely
            st.success("Analysis Complete!")
            st.markdown(f"### 📝 Generated Caption:")
            st.markdown(f"> **{caption.capitalize()}**")

if __name__ == "__main__":
    main()