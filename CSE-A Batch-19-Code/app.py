# ================ Input Packages =========================

import streamlit as st

import base64
import matplotlib.image as mpimg
import cv2

import matplotlib.pyplot as plt 
from streamlit_option_menu import option_menu


# ================ Background image ==============================


st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:36px;font-family:concat">{"Multimodal biometric system"}</h1>', unsafe_allow_html=True)


def add_bg_from_local(image_file):
    with open(image_file, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read())
    st.markdown(
    f"""
    <style>
    .stApp {{
        background-image: url(data:image/{"png"};base64,{encoded_string.decode()});
        background-size: cover
    }}
    </style>
    """,
    unsafe_allow_html=True
    )
add_bg_from_local('1.avif')



selected = option_menu(
    menu_title=None, 
    options=["Fingerprint","Palmprint","Voice","Overall Result"],  
    orientation="horizontal",
)


st.markdown(
    """
    <style>
    .option_menu_container {
        position: fixed;
        top: 20px;
        right: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


if selected == "Fingerprint":
    
    
       
    #====================== READ A INPUT IMAGE =========================
    
    fileneme = st.file_uploader("Upload a image")
    
    if fileneme is None:
        
        st.text("Kindly upload input image....")
    
    else:
        # selected_image_name = fileneme.name
        #====================== READ A INPUT IMAGE =========================
        
        # from tkinter.filedialog import askopenfilename
        # fileneme = askopenfilename()
        
        col1,col2,col3 = st.columns(3)
        
        with col2:
        
            img = mpimg.imread(fileneme)
            plt.imshow(img)
            plt.axis ('off')
            plt.savefig("Ori.png")
            plt.show()
            
            
            st.image(img,caption='Original Image')
        
        
        #============================ PREPROCESS =================================
        
        #==== RESIZE IMAGE ====
        
        resized_image = cv2.resize(img,(300,300))
        img_resize_orig = cv2.resize(img,((50, 50)))
        
    
                 
        #==== GRAYSCALE IMAGE ====
        
        
        
        try:            
            gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
            
        except:
            gray1 = img_resize_orig
           
    
        
        
        # ------------------------- 4. IMAGE SPLITTING -------------------------
        
        
            
        #==== TRAIN DATA FEATURES ====
        
        import pickle
        
        with open('dot.pickle', 'rb') as f:
            dot1 = pickle.load(f)
          
        
        import pickle
        with open('labels.pickle', 'rb') as f:
            labels1 = pickle.load(f)     
        
        
        # --------------------------------- PREDICTION ----------------------------
        
        
        import os
        import numpy as np
        
        
        from sklearn.model_selection import train_test_split
        
         # 1 
        
        data_1 = os.listdir('Dataset/FingerPrint/data1')
           
        data_2 = os.listdir('Dataset/FingerPrint/data2')
           
        
        
        class_names = {
             0: 'Authorized',
             1: 'Not'}
        
        
        
        Total_length = data_1 + data_2 
        
        temp_data1 = []
        for ijk in range(0, len(dot1)):
             temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))  # Comparing with gray1
             temp_data1.append(temp_data)
        
        
        temp_data1 = np.array(temp_data1)
        
        zz = np.where(temp_data1 == 1)
    
        if zz[0].size > 0: 
            identified_class = labels1[zz[0][0]]  
            print("----------------------------------------")
            if identified_class in class_names:
                print(f"Identified Palmprint as {class_names[identified_class]}")
                aa = "Identified fingerprint is  " + class_names[identified_class]
                st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:30px;font-family:Caveat, sans-serif;">{aa}</h1>', unsafe_allow_html=True)
                import pickle
                finger=class_names[identified_class]
                with open('finger_res.pickle', 'wb') as f:
                    pickle.dump(finger, f)
            else:
                print("Class not recognized.")
            print("----------------------------------------")
            
        
        

if selected == "Palmprint":
    
    
       
    #====================== READ A INPUT IMAGE =========================
    
    fileneme = st.file_uploader("Upload a image")
    
    if fileneme is None:
        
        st.text("Kindly upload input image....")
    
    else:
        # selected_image_name = fileneme.name
        #====================== READ A INPUT IMAGE =========================
        
        # from tkinter.filedialog import askopenfilename
        # fileneme = askopenfilename()
        
        col1,col2,col3 = st.columns(3)
        
        with col2:
        
            img = mpimg.imread(fileneme)
            plt.imshow(img)
            plt.axis ('off')
            plt.savefig("Ori.png")
            plt.show()
            
            
            st.image(img,caption='Original Image')
        
        
        #============================ PREPROCESS =================================
        
        #==== RESIZE IMAGE ====
        
        resized_image = cv2.resize(img,(300,300))
        img_resize_orig = cv2.resize(img,((50, 50)))
        
    
                 
        #==== GRAYSCALE IMAGE ====
        
        
        
        try:            
            gray1 = cv2.cvtColor(img_resize_orig, cv2.COLOR_BGR2GRAY)
            
        except:
            gray1 = img_resize_orig
           
    
        
        
        # ------------------------- 4. IMAGE SPLITTING -------------------------
        
        
            
        #==== TRAIN DATA FEATURES ====
        
        import pickle
        
        with open('dot_palm.pickle', 'rb') as f:
            dot1 = pickle.load(f)
          
        
        import pickle
        with open('labels_palm.pickle', 'rb') as f:
            labels1 = pickle.load(f)     
        
        
        # --------------------------------- PREDICTION ----------------------------
        
        
        import os
        import numpy as np
        
        
        from sklearn.model_selection import train_test_split
        
         # 1 
        
        data_1 = os.listdir('Dataset/PalmPrint/data1')
          
        data_2 = os.listdir('Dataset/PalmPrint/data2')
           
        
                
        class_names = {
            2: 'Authorized',
            3: 'Un-Authorized'}

        
        
        
        Total_length = data_1 + data_2 
        
        temp_data1 = []
        for ijk in range(0, len(dot1)):
             temp_data = int(np.mean(dot1[ijk]) == np.mean(gray1))  # Comparing with gray1
             temp_data1.append(temp_data)
        
        
        temp_data1 = np.array(temp_data1)
        
        zz = np.where(temp_data1 == 1)
    
        if zz[0].size > 0: 
            identified_class = labels1[zz[0][0]]  
            print("----------------------------------------")
            if identified_class in class_names:
                print(f"Identified Palmprint as {class_names[identified_class]}")
                aa = "Identified Palmprint is  " + class_names[identified_class]
                st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:30px;font-family:Caveat, sans-serif;">{aa}</h1>', unsafe_allow_html=True)
                import pickle
                finger=class_names[identified_class]
                with open('palm_res.pickle', 'wb') as f:
                    pickle.dump(finger, f)
            else:
                print("Class not recognized.")
            print("----------------------------------------")        
            
            

if selected == "Voice":
    
    import streamlit as st
    import numpy as np
    import librosa
    import pickle
    from sklearn.ensemble import RandomForestClassifier
    import os
    
    # Load the pre-trained model (pickle file)
    def load_model_from_pickle(file_path='audio_classifier.pkl'):
        with open(file_path, 'rb') as f:
            model = pickle.load(f)
        return model
    
    # Pre-processing: Noise Injection
    def noise_injection(audio, noise_factor=0.005):
        noise = np.random.randn(len(audio))
        noisy_audio = audio + noise_factor * noise
        return np.clip(noisy_audio, -1.0, 1.0)
    
    # Feature Extraction: Zero Crossing Rate
    def extract_features(audio):
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        return np.mean(zcr)
    
    # Prediction: Process uploaded audio and classify
    def predict_audio(clf, audio_file, noise_factor=0.005):
        # Load and preprocess the input audio file
        audio, sr = librosa.load(audio_file, sr=None)
        
        # Apply noise injection
        audio = noise_injection(audio, noise_factor)
        
        # Extract features
        feature = extract_features(audio).reshape(1, -1)  # Reshape to match the classifier input
        
        # Make prediction
        prediction = clf.predict(feature)
        
        # Return result as "Fake" or "Real"
        return "Un-Authorized" if prediction == 1 else "Authorized"
    
    # Streamlit App
    def main():
        # st.title("Audio Classifier - Fake or Real")
    
        # Load the trained model
        model_path = 'audio_classifier.pkl'
        if os.path.exists(model_path):
            clf = load_model_from_pickle(model_path)
            st.success("Model loaded successfully!")
        else:
            st.error("Model not found. Please train the model first.")
            return
    
        # File uploader widget
        uploaded_file = st.file_uploader("Upload an Audio File", type=["wav"])
        
        if uploaded_file is not None:
            # Predict using the uploaded file
            st.audio(uploaded_file, format="audio/wav")  
            result = predict_audio(clf, uploaded_file)
            aa="Identified Audio is " +str(result)
            st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:30px;font-family:Caveat, sans-serif;">{aa}</h1>', unsafe_allow_html=True)
            import pickle
            voice_redd=result
            with open('voice_res.pickle', 'wb') as f:
                pickle.dump(voice_redd, f)
            # st.write(f"The audio file is: {result}")
    
    # Run the Streamlit app
    if __name__ == "__main__":
        main()
                
            
            
            
            
if selected=="Overall Result":
    import pickle
    
    # Function to perform majority voting
    def majority_voting(f1, p1, v1):
        # Convert each result to a boolean: True for 'authorized', False for 'not authorized'
        votes = [f1 == 'Authorized', p1 == 'Authorized', v1 == 'Authorized']
        
        # Majority voting: if more than 1 is 'authorized', return 'authorized'
        return 'Authorized' if sum(votes) > 1 else 'Un-Authorized'
    
    # Function to require all to be 'authorized'
    def all_must_be_authorized(f1, p1, v1):
        if f1 == 'Authorized' and p1 == 'Authorized' and v1 == 'Authorized':
            return 'Authorized'
        else:
            return 'Un-Authorized'
    
    # Function to authorize if any of the three are 'authorized'
    def any_authorized(f1, p1, v1):
        if f1 == 'authorized' or p1 == 'authorized' or v1 == 'authorized':
            return 'authorized'
        else:
            return 'Un-Authorized'
    
    # Load the pickle files
    with open('finger_res.pickle', 'rb') as f:
        f1 = pickle.load(f)
    
    with open('palm_res.pickle', 'rb') as f:
        p1 = pickle.load(f)
    
    with open('voice_res.pickle', 'rb') as f:
        v1 = pickle.load(f)
    
    # Print out the individual predictions
    print(f"Finger Prediction: {f1}")
    print(f"Palm Prediction: {p1}")
    print(f"Voice Prediction: {v1}")
    
    # Get overall prediction based on majority voting, all must be authorized, or any authorized
    # Change the function call as per your chosen rule
    overall_prediction = majority_voting(f1, p1, v1)  # or use all_must_be_authorized or any_authorized
    print(f"Overall Prediction: {overall_prediction}")
    aa="Overall Prediction " + str(overall_prediction)
    if overall_prediction == "Authorized":
        import webbrowser
        # st.success(f"Welcome back, {user_name}! Login successful!")
        html_path = "D:/batch-19/CODE/dynamic.html"
        webbrowser.open_new_tab(f"file:///{html_path}")
    else:
        st.markdown(f'<h1 style="color:#000000;text-align: center;font-size:30px;font-family:Caveat, sans-serif;">{aa}</h1>', unsafe_allow_html=True)