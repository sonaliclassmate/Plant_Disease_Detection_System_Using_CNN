import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# side bar
st.sidebar.title("Plant Disease Detection Dashboard")
app_mode = st.sidebar.selectbox("Select page", ["Home","About","Disease Prediction"])


# Home page

if(app_mode == "Home"):
  st.header("Plant Disease Detection System")
  image_path = "F:\Plant_Disease_Detection_System_Using_CNN\home_page.jpeg"
  st.image(image_path, use_column_width=True)
  st.markdown("""
   Welcome to the Plant Disease Detection System! 🌿🔍

    Our mission is to help in identifying plant diseases efficiently. Upload an image of a plant, and our system will analyze it to detect any signs of diseases. Together, let's protect our crops and ensure a healthier harvest!

    ### How It Works
    1. **Upload Image:** Go to the **Disease Recognition** page and upload an image of a plant with suspected diseases.
    2. **Analysis:** Our system will process the image using advanced algorithms to identify potential diseases.
    3. **Results:** View the results and recommendations for further action.

    ### Why Choose Us?
    - **Accuracy:** Our system utilizes state-of-the-art machine learning techniques for accurate disease detection.
    - **User-Friendly:** Simple and intuitive interface for seamless user experience.
    - **Fast and Efficient:** Receive results in seconds, allowing for quick decision-making.

    ### Get Started
    Click on the **Disease Prediction** page in the sidebar to upload an image and experience the power of our Plant Disease Recognition System!

    ### About Us
    Learn more about the project, our team, and our goals on the **About** page.
  """)

#About Page

elif(app_mode == "About"):
  st.header("About Us")
  st.markdown("""

  #### About Dataset
  This dataset is recreated using offline augmentation from the original dataset. The original dataset can be found on this github repo. This dataset consists of healthy and diseased crop leaves which is categorized into 7 different classes. The total dataset is divided into 80/20 ratio of training and validation set preserving the directory structure. A new directory containing 33 test images is created later for prediction purpose.
  #### Content
  1. Train (13493 images)
  2. Valid (3369 images)
  3. Test ( images)

   """)

# predication page
elif(app_mode=="Disease Prediction"):

  
  # Load the trained model (cache to avoid reloading on every run)
  @st.cache_resource
  def load_model():
      model = tf.keras.models.load_model(
        "F:/Msc Data Science/Sem3/pro_ui/trained_efficientnet_modelJN.h5"
      )
      return model

  model = load_model()

  # Define class names (must match your training order)
  class_names = [
    'Apple___Apple_scab',
    'Apple___Black_rot',
    'Apple___Cedar_apple_rust',
    'Apple___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy'
  ]

  st.title("Plant Disease Detection")
  st.write("Upload a leaf image to predict the disease.")

  uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

  if uploaded_file is not None:
      # Display the uploaded image
      image = Image.open(uploaded_file)
      st.image(image, caption='Uploaded Image', use_column_width=True)

      # Preprocess the image for EfficientNet
      img = image.convert("RGB")
      img = img.resize((224, 224))
      img_array = np.array(img)
      img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)

      # Make prediction
      predictions = model.predict(img_array)
      result_index = np.argmax(predictions)
      model_prediction = class_names[result_index]
      confidence = np.max(predictions)

      # Display result
      #st.success(f"Predicted Disease: {model_prediction} (Confidence: {confidence:.2%})")
       # Set your threshold (e.g., 60%)
      threshold = 0.6

      if confidence < threshold:
          st.warning("The model is not trained for this disease. We will work on that.")
      else:
          st.success(f"Predicted Disease: {model_prediction} (Confidence: {confidence:.2%})")
