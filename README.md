\# SilentVoice: An Indian Sign Language Alphabet Recognition System Using Deep Learning



SilentVoice is a deep learning-based project developed to recognize the English alphabet (A–Z) in Indian Sign Language (ISL) using hand gesture images.



The system uses a Convolutional Neural Network (CNN) to classify hand gestures. It also uses OpenCV and MediaPipe for hand detection and localization, with a Streamlit interface for interaction and webcam-based recognition.



\## Features



\- Recognition of ISL alphabet gestures from A to Z.

\- CNN-based image classification.

\- Hand detection and localization using MediaPipe and OpenCV.

\- Live webcam interface using Streamlit and WebRTC.

\- Text output based on recognized alphabet gestures.

\- Text-to-speech functionality.



\## Technologies Used



\- Python

\- TensorFlow and Keras

\- NumPy

\- OpenCV

\- MediaPipe

\- Streamlit

\- Streamlit-WebRTC

\- PyAV



\## Model Details



\- Model architecture: Convolutional Neural Network (CNN)

\- Number of classes: 26 (A–Z)

\- Input image size: 128 × 128 pixels

\- Input format: RGB

\- Selected model: `models/alphabet\_model\_v2.keras`

\- Reported test accuracy for Model V2: \*\*86.53%\*\*



The reported accuracy is based on the project's test dataset. It does not guarantee the same performance under different lighting, backgrounds, camera positions, or real-world conditions.



\## Project Structure



```text

SilentVoice/

│

├── app.py

├── requirements.txt

├── README.md

│

├── models/

│   ├── alphabet\_model.keras

│   ├── alphabet\_model\_v2.keras

│   ├── alphabet\_confusion\_matrix.png

│   ├── alphabet\_confusion\_matrix\_v2.png

│   └── v2\_training\_accuracy.png

│

└── scripts/

&#x20;   ├── train\_alphabet\_model.py

&#x20;   ├── train\_alphabet\_model\_v2.py

&#x20;   └── other project scripts

```



The dataset and local Python virtual environment are not included in this repository.



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd SilentVoice

```



Replace `YOUR\_GITHUB\_REPOSITORY\_URL` with the actual repository URL.



\### 2. Create a virtual environment



```bash

python -m venv venv

```



\### 3. Activate the virtual environment



For Windows PowerShell:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Run the application



```bash

streamlit run app.py

```



The application will open in your browser.



\## Dataset



The project uses an Indian Sign Language alphabet image dataset organized into 26 classes (A–Z).



The dataset is not included in this repository. Anyone wishing to retrain the model must obtain the dataset separately and organize it according to the training scripts' expected directory structure. Please check the dataset's original terms before using or redistributing it.



\## Current Scope and Limitations



SilentVoice currently focuses on alphabet-level gesture recognition. It is a prototype and is not a complete continuous sign language translation system.



Recognition performance may vary with hand positioning, lighting, background conditions, and camera quality. Continuous sentence-level translation and further improvements are possible areas of future development.



\## Project Outcome



The V2 CNN model achieved a reported test accuracy of 86.53% on the project's test split. Training and evaluation visualizations are available in the `models` directory.



\---



\*\*SilentVoice\*\*  

Developed as a B.Tech Computer Science and Engineering (Artificial Intelligence and Machine Learning) project.

