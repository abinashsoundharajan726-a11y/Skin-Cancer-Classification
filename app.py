import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras import models
from datetime import datetime
import time
import cv2

# Set page configuration
st.set_page_config(
    page_title="Skin Cancer Classification",
    page_icon="🔬",
    layout="wide"
)


# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 20px;
        background-color: #f8f9fa;
    }
    
    .title-container {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin-bottom: 30px;
    }
    
    .upload-container {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 20px 0;
    }
    
    .results-container {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .prediction-box {
        background-color: #f1f8ff;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .confidence-bar {
        height: 20px;
        background-color: #e9ecef;
        border-radius: 10px;
        margin: 10px 0;
    }
    
    .header-text {
        color: #2c3e50;
        font-size: 36px;
        font-weight: bold;
    }
    
    .subheader-text {
        color: #34495e;
        font-size: 18px;
    }
    </style>
""", unsafe_allow_html=True)

# Define skin condition classes
conditions = ['Actinic Keratosis', 'Basal cell carcinoma', 'Dermatofibroma', 'Melanoma']
condition_colors = ['#FF9F40', '#FF6B6B', '#4ECDC4', '#45B7D1']

@st.cache_resource
def load_model(model_path):
    try:
        return models.load_model(model_path)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def process_image(image, target_size=128):
    try:
        img = image.resize((target_size, target_size), Image.LANCZOS)
        
        return np.expand_dims(img, axis=0)
    except Exception as e:
        st.error(f"Error processing image: {str(e)}")
        return None

def main():
    # Header Section
    st.markdown("""
        <div class="title-container">
            <h1 class="header-text">🔬 Skin Cancer Classification</h1>
            <p class="subheader-text">Upload a skin lesion image for automated analysis and detection</p>
        </div>
    """, unsafe_allow_html=True)

    # Upload Section
    st.markdown('<div class="upload-container">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=["jpg",  "jpeg"],
        help="Upload a clear image of the skin lesion"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file:
        # Create columns for layout
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="results-container">', unsafe_allow_html=True)
            st.markdown("### Input Image")
            image = Image.open(uploaded_file)
            desired_size=128
            imgg = image.resize((desired_size, desired_size))
            st.image(image)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="results-container">', unsafe_allow_html=True)
            st.markdown("### Analysis Results")
            
            with st.spinner("Analyzing image..."):
                # Process image and make prediction
                processed_img = process_image(image)
                model = load_model('Trained_Models/LastModel.h5')
                
                if model and processed_img is not None:
                    start_time = time.time()
                    prediction = model.predict(processed_img)
                    process_time = time.time() - start_time

                    # Get prediction results
                    pred_idx = np.argmax(prediction[0])
                    confidence = prediction[0][pred_idx] * 100

                    # Display primary prediction
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    st.markdown("#### Primary Diagnosis")
                    st.markdown(f"""
                        <h3 style='color: {condition_colors[pred_idx]};'>
                            {conditions[pred_idx]}
                        </h3>
                    """, unsafe_allow_html=True)
                    st.progress(int(confidence))
                    st.markdown(f"Confidence: {confidence:.1f}%")
                    st.markdown('</div>', unsafe_allow_html=True)

                    # Display top 3 predictions
                    st.markdown("#### Top 3 Predictions")
                    top_3_idx = np.argsort(prediction[0])[-3:][::-1]
                    for i, idx in enumerate(top_3_idx):
                        prob = prediction[0][idx] * 100
                        st.markdown(f"{i+1}. {conditions[idx]}: {prob:.1f}%")

                    # Display analysis metadata
                    st.markdown("#### Analysis Details")
                    st.markdown(f"""
                        - Image Size: {image.size[0]}x{image.size[1]} pixels
                        - Analysis Time: {process_time:.2f} seconds
                        - Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    """)

            st.markdown('</div>', unsafe_allow_html=True)

    # Information Section
    st.markdown("""
        ---
        ### About This Tool
        This application uses advanced deep learning to analyze skin lesion images and detect potential skin cancer conditions.
        
        #### How to Use:
        1. Upload a clear image of the skin lesion
        2. Wait for the automatic analysis
        3. Review the detailed results and predictions
        
        """)

if __name__ == '__main__':
    main()
