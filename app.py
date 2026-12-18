
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import mediapipe as mp
import av
import time
import threading

from pathlib import Path
from collections import deque, Counter
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# ==========================================
# 1. SETTINGS
# ==========================================

st.set_page_config(
    page_title="SilentVoice | ISL Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = Path("models/alphabet_model_v2.keras")

IMG_SIZE = (128, 128)
CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

CONFIDENCE_THRESHOLD = 0.70
MAX_HANDS = 2

DEBUG_CROP_PATH = Path("debug_webcam_crop.jpg")


# ==========================================
# 2. CUSTOM UI DESIGN
# ==========================================

st.html("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at 5% 12%,
            rgba(167, 115, 255, 0.27), transparent 32%),
        radial-gradient(ellipse at 95% 15%,
            rgba(255, 105, 180, 0.18), transparent 30%),
        radial-gradient(ellipse at 80% 85%,
            rgba(129, 83, 255, 0.22), transparent 35%),
        linear-gradient(135deg,
            #100D1D 0%, #19132B 48%, #100D20 100%);
    color: #F8F4FF;
}

.stApp::before {
    content: "";
    position: fixed;
    width: 460px;
    height: 460px;
    top: 100px;
    right: -190px;
    border-radius: 42% 58% 65% 35% / 45% 40% 60% 55%;
    background: linear-gradient(
        135deg,
        rgba(193, 137, 255, 0.19),
        rgba(255, 117, 190, 0.08)
    );
    filter: blur(3px);
    pointer-events: none;
    z-index: 0;
}

.stApp::after {
    content: "";
    position: fixed;
    width: 370px;
    height: 370px;
    bottom: -150px;
    left: -120px;
    border-radius: 58% 42% 35% 65% / 55% 45% 55% 45%;
    background: linear-gradient(
        145deg,
        rgba(145, 105, 255, 0.20),
        rgba(255, 130, 190, 0.08)
    );
    filter: blur(3px);
    pointer-events: none;
    z-index: 0;
}

.main .block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    position: relative;
    z-index: 1;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, p, label {
    color: #F8F4FF;
}

.hero-card {
    position: relative;
    overflow: hidden;
    padding: 36px;
    border: 1px solid rgba(224, 203, 255, 0.18);
    border-radius: 27px;
    background: linear-gradient(
        115deg,
        rgba(117, 78, 166, 0.31),
        rgba(44, 31, 67, 0.60),
        rgba(106, 62, 113, 0.23)
    );
    backdrop-filter: blur(18px);
    margin-bottom: 28px;
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.12);
}

.hero-tag {
    display: inline-block;
    padding: 8px 14px;
    border-radius: 30px;
    background: rgba(215, 255, 99, 0.11);
    border: 1px solid rgba(215, 255, 99, 0.28);
    color: #D7FF63;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.5px;
}

.hero-title {
    font-size: clamp(40px, 6vw, 68px);
    line-height: 1.04;
    font-weight: 850;
    margin: 22px 0 15px;
    letter-spacing: -2.8px;
    color: #FFFFFF;
}

.hero-title span {
    background: linear-gradient(
        90deg,
        #D7B5FF,
        #FF9DCE,
        #C7A5FF
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    color: #C7BCD9;
    font-size: 16px;
    max-width: 650px;
    line-height: 1.75;
}

.section-heading {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.8px;
    margin: 28px 0 5px;
    color: #F8F4FF;
}

.section-caption {
    color: #AFA2C4;
    font-size: 13px;
    margin-bottom: 17px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(35, 27, 51, 0.73);
    border: 1px solid rgba(220, 197, 255, 0.16);
    border-radius: 20px;
    backdrop-filter: blur(15px);
}

.stButton > button {
    border-radius: 13px;
    min-height: 46px;
    border: 1px solid rgba(221, 192, 255, 0.25);
    background: linear-gradient(110deg, #8055C7, #B66BC8);
    color: white;
    font-weight: 750;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border: 1px solid #E5C9FF;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 7px 24px rgba(174, 112, 255, 0.27);
}

.stTextArea textarea {
    background: rgba(17, 13, 29, 0.88) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(206, 174, 255, 0.25) !important;
    border-radius: 15px !important;
    font-size: 17px !important;
}

.stTextArea textarea:focus {
    border-color: #C99AFF !important;
    box-shadow: 0 0 0 1px #C99AFF !important;
}

div[data-testid="stMetric"] {
    background: rgba(35, 27, 51, 0.78);
    border: 1px solid rgba(220, 197, 255, 0.16);
    padding: 18px;
    border-radius: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #BDAFD0;
}

div[data-testid="stMetricValue"] {
    color: #E5C9FF;
}

div[data-testid="stVideo"] {
    border-radius: 17px;
    overflow: hidden;
    border: 1px solid rgba(215, 181, 255, 0.25);
}

div[data-testid="stAlert"] {
    border-radius: 14px;
}

hr {
    border-color: rgba(220, 197, 255, 0.15);
}

.stCaption {
    color: #AFA2C4 !important;
}

.footer-text {
    text-align: center;
    color: #9D91B0;
    font-size: 12px;
    padding: 22px 0 5px;
    letter-spacing: 0.7px;
    line-height: 1.9;
}

@media (max-width: 768px) {
    .main .block-container {
        padding: 1.2rem 1rem;
    }

    .hero-card {
        padding: 24px 20px;
    }

    .hero-title {
        font-size: 43px;
    }
}

</style>
""")


# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()


# ==========================================
# 4. SHARED STATE
# ==========================================

shared_state = {
    "message": "",
    "prediction": "Waiting for hand...",
    "confidence": 0.0,
    "hand_count": 0,
    "bbox": None,
    "lock": threading.Lock()
}


# ==========================================
# 5. MEDIAPIPE HAND DETECTION
# ==========================================

mp_hands = mp.solutions.hands


def get_hand_crop(frame, hand_landmarks_list):

    height, width, _ = frame.shape

    x_coordinates = []
    y_coordinates = []

    for hand_landmarks in hand_landmarks_list:

        for landmark in hand_landmarks.landmark:

            x_coordinates.append(
                int(landmark.x * width)
            )

            y_coordinates.append(
                int(landmark.y * height)
            )

    if not x_coordinates or not y_coordinates:
        return None, None

    x_min = min(x_coordinates)
    x_max = max(x_coordinates)

    y_min = min(y_coordinates)
    y_max = max(y_coordinates)

    hand_width = x_max - x_min
    hand_height = y_max - y_min

    # Smaller margin around the hand.
    margin = int(
        max(hand_width, hand_height) * 0.12
    )

    side = max(
        hand_width,
        hand_height
    ) + (2 * margin)

    # Prevent invalid crop dimensions.
    side = max(side, 1)

    center_x = (x_min + x_max) // 2
    center_y = (y_min + y_max) // 2

    half_side = side // 2

    x1 = center_x - half_side
    y1 = center_y - half_side

    x2 = x1 + side
    y2 = y1 + side

    # Shift crop inside the frame.
    if x1 < 0:
        x2 -= x1
        x1 = 0

    if y1 < 0:
        y2 -= y1
        y1 = 0

    if x2 > width:
        x1 -= (x2 - width)
        x2 = width

    if y2 > height:
        y1 -= (y2 - height)
        y2 = height

    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(width, x2)
    y2 = min(height, y2)

    if x2 <= x1 or y2 <= y1:
        return None, None

    cropped_hand = frame[y1:y2, x1:x2]

    if cropped_hand.size == 0:
        return None, None

    return cropped_hand, (
        x1,
        y1,
        x2,
        y2
    )


# ==========================================
# 6. VIDEO PROCESSOR
# ==========================================

class ISLVideoProcessor:

    def __init__(self, *args, **kwargs):

        self.frame_lock = threading.Lock()
        self.latest_frame = None

        self.new_frame = threading.Event()
        self.stop_event = threading.Event()

        self.predictions = deque(maxlen=3)

        # Save only the first detected hand crop.
        self.crop_saved = False

        self.last_accepted_letter = None
        self.last_accepted_time = 0

        self.low_confidence_count = 0

        self.worker_thread = threading.Thread(
            target=self.prediction_worker,
            daemon=True
        )

        self.worker_thread.start()

    def prediction_worker(self):

        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as hands_detector:

            while not self.stop_event.is_set():

                self.new_frame.wait(timeout=0.1)

                if self.stop_event.is_set():
                    break

                with self.frame_lock:

                    if self.latest_frame is None:
                        self.new_frame.clear()
                        continue

                    frame = self.latest_frame.copy()
                    self.new_frame.clear()

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands_detector.process(rgb_frame)

                if not results.multi_hand_landmarks:

                    self.predictions.clear()
                    self.low_confidence_count += 1

                    with shared_state["lock"]:

                        shared_state["prediction"] = "No hand detected"
                        shared_state["confidence"] = 0.0
                        shared_state["hand_count"] = 0
                        shared_state["bbox"] = None

                    if self.low_confidence_count >= 3:
                        self.last_accepted_letter = None

                    continue

                self.low_confidence_count = 0

                hand_landmarks_list = results.multi_hand_landmarks

                hand_count = len(hand_landmarks_list)

                hand_crop, bbox = get_hand_crop(
                    frame,
                    hand_landmarks_list
                )

                if hand_crop is None:
                    continue

                # ==================================
                # SAVE FIRST WEBCAM CROP
                # ==================================

                if not self.crop_saved:

                    try:

                        success = cv2.imwrite(
                            str(DEBUG_CROP_PATH.resolve()),
                            hand_crop
                        )

                        if success:
                            self.crop_saved = True

                            print(
                                "Debug crop saved:",
                                DEBUG_CROP_PATH.resolve()
                            )

                        else:
                            print("Could not write debug crop.")

                    except Exception as e:

                        print(
                            f"Debug crop error: {e}"
                        )

                # ==================================
                # PREPROCESS IMAGE
                # ==================================

                resized = cv2.resize(
                    hand_crop,
                    IMG_SIZE
                )

                resized = cv2.cvtColor(
                    resized,
                    cv2.COLOR_BGR2RGB
                )

                input_image = np.expand_dims(
                    resized.astype(np.float32),
                    axis=0
                )

                # ==================================
                # MODEL PREDICTION
                # ==================================

                predictions = model(
                    input_image,
                    training=False
                ).numpy()[0]

                predicted_index = int(
                    np.argmax(predictions)
                )

                confidence = float(
                    predictions[predicted_index]
                )

                predicted_letter = CLASSES[predicted_index]

                if confidence >= CONFIDENCE_THRESHOLD:
                    self.predictions.append(predicted_letter)

                else:
                    self.predictions.clear()

                stable_letter = None

                if len(self.predictions) == 3:

                    counts = Counter(self.predictions)

                    most_common_letter, count = (
                        counts.most_common(1)[0]
                    )

                    if count >= 2:
                        stable_letter = most_common_letter

                with shared_state["lock"]:

                    shared_state["prediction"] = (
                        stable_letter
                        if stable_letter is not None
                        else predicted_letter
                    )

                    shared_state["confidence"] = confidence
                    shared_state["hand_count"] = hand_count
                    shared_state["bbox"] = bbox

                current_time = time.time()

                if (
                    stable_letter is not None
                    and stable_letter != self.last_accepted_letter
                    and current_time - self.last_accepted_time >= 1.0
                ):

                    with shared_state["lock"]:
                        shared_state["message"] += stable_letter

                    self.last_accepted_letter = stable_letter
                    self.last_accepted_time = current_time

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(format="bgr24")

        with self.frame_lock:
            self.latest_frame = frame.copy()

        self.new_frame.set()

        display_frame = frame.copy()

        with shared_state["lock"]:

            prediction = shared_state["prediction"]
            confidence = shared_state["confidence"]
            hand_count = shared_state["hand_count"]
            bbox = shared_state["bbox"]

        if bbox is not None:

            x_min, y_min, x_max, y_max = bbox

            cv2.rectangle(
                display_frame,
                (x_min, y_min),
                (x_max, y_max),
                (170, 100, 255),
                2
            )

        cv2.putText(
            display_frame,
            f"Prediction: {prediction}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (210, 160, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Confidence: {confidence * 100:.1f}%",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Hands detected: {hand_count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return av.VideoFrame.from_ndarray(
            display_frame,
            format="bgr24"
        )

    def on_ended(self):

        self.stop_event.set()
        self.new_frame.set()

        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2)


# ==========================================
# 7. HERO SECTION
# ==========================================

st.html("""
<div class="hero-card">

    <span class="hero-tag">
        ✦ AI POWERED · INDIAN SIGN LANGUAGE
    </span>

    <div class="hero-title">
        Your hands.<br>
        <span>Your voice.</span>
    </div>

    <div class="hero-description">
        Breaking communication barriers, one gesture at a time.
        Show an ISL alphabet sign and let SilentVoice recognise it.
    </div>

</div>
""")


# ==========================================
# 8. LIVE CAMERA
# ==========================================

st.html("""
<div class="section-heading">
    01 / Live Recognition
</div>

<div class="section-caption">
    Turn on your camera and position your hand inside the frame.
</div>
""")

camera_col, info_col = st.columns([1.65, 1], gap="large")

with camera_col:

    with st.container(border=True):

        st.markdown("**📷 CAMERA FEED**")

        webrtc_ctx = webrtc_streamer(
            key="silentvoice-camera",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=ISLVideoProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 320},
                    "height": {"ideal": 240},
                    "frameRate": {
                        "ideal": 10,
                        "max": 12
                    }
                },
                "audio": False
            },
            async_processing=False
        )

with info_col:

    with st.container(border=True):

        st.markdown("**✦ HOW TO USE**")

        st.markdown("""
        **01** — Start your camera.

        **02** — Show an ISL alphabet sign.

        **03** — Keep your hand visible.

        **04** — Wait for a stable prediction.

        **05** — Build your message letter by letter.
        """)

        st.caption("Use one or two hands depending on the sign.")


# ==========================================
# 9. LIVE PREDICTION
# ==========================================

st.html("""
<div class="section-heading">
    02 / AI Detection
</div>

<div class="section-caption">
    Your recognition results, updated live.
</div>
""")

with shared_state["lock"]:

    current_prediction = shared_state["prediction"]
    current_confidence = shared_state["confidence"]
    current_hand_count = shared_state["hand_count"]

prediction_col, confidence_col, hands_col = st.columns(3)

with prediction_col:
    st.metric("✦ Detected Letter", current_prediction)

with confidence_col:
    st.metric("◉ Confidence", f"{current_confidence * 100:.1f}%")

with hands_col:
    st.metric("✋ Hands Detected", current_hand_count)


# ==========================================
# 10. MESSAGE BUILDER
# ==========================================

st.html("""
<div class="section-heading">
    03 / Your Voice Space
</div>

<div class="section-caption">
    Every recognised letter comes together to form your message.
</div>
""")

if "message_input" not in st.session_state:
    st.session_state.message_input = ""

if "last_shared_message" not in st.session_state:
    st.session_state.last_shared_message = ""


def sync_message():

    with shared_state["lock"]:

        shared_state["message"] = st.session_state.message_input

        st.session_state.last_shared_message = (
            st.session_state.message_input
        )


with shared_state["lock"]:
    current_shared_message = shared_state["message"]

if current_shared_message != st.session_state.last_shared_message:

    st.session_state.message_input = current_shared_message

    st.session_state.last_shared_message = current_shared_message


with st.container(border=True):

    st.markdown("**YOUR MESSAGE ✨**")

    st.text_area(
        "Your recognised message",
        key="message_input",
        height=130,
        placeholder="Your recognised letters will appear here...",
        on_change=sync_message,
        label_visibility="collapsed"
    )

    st.caption("Tip: Use Add Space to separate words.")

    col1, col2, col3 = st.columns(3)

    with col1:

        if st.button("＋ Add Space", use_container_width=True):

            with shared_state["lock"]:
                shared_state["message"] += " "
                updated = shared_state["message"]

            st.session_state.message_input = updated
            st.session_state.last_shared_message = updated

            st.rerun()

    with col2:

        if st.button("⌫ Clear", use_container_width=True):

            with shared_state["lock"]:
                shared_state["message"] = ""

            st.session_state.message_input = ""
            st.session_state.last_shared_message = ""

            st.rerun()

    with col3:

        if st.button("♫ Speak", use_container_width=True):

            message = st.session_state.message_input.strip()

            if message:

                try:

                    import pyttsx3

                    engine = pyttsx3.init()
                    engine.say(message)
                    engine.runAndWait()
                    engine.stop()

                    st.success("Speech generated on the server.")

                except Exception as e:
                    st.error(f"Text-to-speech error: {e}")

            else:
                st.warning("Build a message before using Speak.")


# ==========================================
# 11. ABOUT SILENTVOICE
# ==========================================

st.html("""
<div class="section-heading">
    04 / About SilentVoice
</div>
""")

with st.container(border=True):

    st.markdown("""
    ### Communication should have no barriers.

    SilentVoice is an Indian Sign Language alphabet
    recognition project that uses computer vision
    and deep learning to recognise hand gestures
    and convert recognised letters into text.
    """)

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.markdown("**🤖 Deep Learning**")
        st.caption("Alphabet classification")

    with feature2:
        st.markdown("**✋ Hand Detection**")
        st.caption("MediaPipe integration")

    with feature3:
        st.markdown("**💬 Text Output**")
        st.caption("Build messages from letters")


# ==========================================
# 12. FOOTER
# ==========================================

st.html("""
<hr>

<div class="footer-text">
    SILENTVOICE ✦ INDIAN SIGN LANGUAGE RECOGNITION
    <br>
    MADE TO CONNECT · MADE WITH PURPOSE
    <br>
    © 2026 SILENTVOICE
</div>
""")
