import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import time
import random
from scipy.spatial import distance as dist
from collections import deque

# -----------------------
# PAGE SETUP
# -----------------------
st.set_page_config(page_title="AI Health Dashboard", layout="wide")
st.title("🩺 AI Health Screening System")

# -----------------------
# CSS STYLING (PRO UI)
# -----------------------
st.markdown("""
<style>
.health-title {
    font-size:30px;
    font-weight:900;
    color:#0f62fe;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 10px;
}

.metric-label {
    font-size:18px;
    font-weight:700;
    color:#333333;
}
</style>
""", unsafe_allow_html=True)

# -----------------------
# RESET FUNCTION
# -----------------------
def reset_all():
    st.session_state.run = False
    st.session_state.show_result = False
    st.session_state.scanned = False
    st.session_state.blink_count = 0
    st.session_state.heart_buffer = deque(maxlen=300)

if "run" not in st.session_state:
    reset_all()

# -----------------------
# BUTTONS
# -----------------------
col_left, col_right = st.columns([2, 1])

with col_left:
    if st.button("▶ START SCAN"):
        reset_all()
        st.session_state.run = True
        st.session_state.scanned = True

    if st.button("⛔ STOP SCAN"):
        st.session_state.run = False

with col_right:
    if st.button("📊 SHOW RESULT ANALYSIS"):
        if not st.session_state.scanned:
            st.warning("Please start scan first 🔍")
        else:
            with st.spinner("🔍 Analyzing health data..."):
                time.sleep(2)
            st.session_state.show_result = True

    if st.button("🔄 REFRESH"):
        reset_all()
        st.rerun()

FRAME = st.empty()

# -----------------------
# MEDIA PIPE
# -----------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

LEFT_EYE = [33, 160, 158, 133, 153, 144]

# -----------------------
# FUNCTIONS
# -----------------------
def ear(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def calculate_bpm(signal):
    if len(signal) < 250:
        return 0

    signal = np.array(signal)
    signal = signal - np.mean(signal)

    fft = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), d=1/30)

    mask = (freqs >= 0.8) & (freqs <= 3.0)

    if not np.any(mask):
        return 0

    fft_filtered = np.abs(fft[mask])
    freqs_filtered = freqs[mask]

    return int(freqs_filtered[np.argmax(fft_filtered)] * 60)

# -----------------------
# CAMERA
# -----------------------
cap = cv2.VideoCapture(0)

eye_closed = False

while cap.isOpened() and st.session_state.run:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face in results.multi_face_landmarks:
            eye = []
            for idx in LEFT_EYE:
                x = int(face.landmark[idx].x * w)
                y = int(face.landmark[idx].y * h)
                eye.append((x, y))

            val = ear(eye)

            if val < 0.21:
                eye_closed = True
            elif val > 0.25 and eye_closed:
                st.session_state.blink_count += 1
                eye_closed = False

    roi = frame[int(h*0.3):int(h*0.6), int(w*0.3):int(w*0.7)]

    if roi.size != 0:
        st.session_state.heart_buffer.append(np.mean(roi[:, :, 1]))

    bpm = calculate_bpm(st.session_state.heart_buffer)

    cv2.putText(frame, f"Blinks: {st.session_state.blink_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"Heart Rate: {bpm} BPM", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    FRAME.image(frame, channels="BGR")

cap.release()

# -----------------------
# RESULT ANALYSIS (UPGRADED UI + RECOMMENDATIONS)
# -----------------------
if st.session_state.show_result:

    blink = st.session_state.blink_count
    bpm = calculate_bpm(st.session_state.heart_buffer)

    fatigue = "Low" if blink < 5 else "Moderate" if blink < 10 else "High"
    stress = "Low" if blink < 8 else "Moderate" if blink < 15 else "High"
    wellness = max(0, 100 - blink * 2)

    # -----------------------
    # HUGE RECOMMENDATION POOL (NEW)
    # -----------------------
    recommendations = []

    fatigue_pool = {
        "High": [
            "You are exhausted 😴 take full rest",
            "Avoid screen usage 📵",
            "Sleep 7–9 hours 🌙",
            "Reduce workload immediately ⚠️",
            "Take a power nap 🛌",
            "Hydrate properly 💧"
        ],
        "Moderate": [
            "Take frequent breaks ⏳",
            "Stretch your body 🤸",
            "Avoid long screen exposure 📱",
            "Walk for 10 minutes 🚶",
            "Listen to calm music 🎧"
        ],
        "Low": [
            "Great energy level 💪",
            "Keep your routine consistent ⭐",
            "You are performing well 🔥",
            "Stay active 🏃",
            "Maintain discipline 📅"
        ]
    }

    stress_pool = {
        "High": [
            "High stress detected 🧠 breathe deeply",
            "Try meditation 🧘",
            "Avoid overthinking ❌",
            "Take mental rest ⚡",
            "Slow down your work pace 🪷"
        ],
        "Moderate": [
            "Manage stress properly 😌",
            "Take short mental breaks 🧠",
            "Do light exercise 🌿",
            "Stay calm and focused 🎯"
        ],
        "Low": [
            "You are mentally stable 😌",
            "Good emotional balance 👍",
            "Keep your calm routine 🌿"
        ]
    }

    heart_pool = {
        "high": [
            "Heart rate is high ❤️ relax",
            "Sit and breathe slowly 🪑",
            "Avoid caffeine ☕",
            "Drink water 💧"
        ],
        "low": [
            "Low heart rate 💙 move lightly",
            "Do stretching 🤸",
            "Walk a bit 🚶"
        ]
    }

    general_pool = [
        "Stay hydrated 💧",
        "Sleep well 😴",
        "Maintain posture 🪑",
        "Avoid junk food 🍔",
        "Exercise daily 🏃",
        "Practice mindfulness 🧘",
        "Take breaks ⏳",
        "Keep positive mindset 🌈",
        "Limit screen time 📱"
    ]

    # dynamic selection
    recommendations += random.sample(fatigue_pool[fatigue], 2)
    recommendations += random.sample(stress_pool[stress], 2)

    if bpm > 100:
        recommendations += random.sample(heart_pool["high"], 2)
    elif bpm < 60 and bpm != 0:
        recommendations += random.sample(heart_pool["low"], 2)

    recommendations += random.sample(general_pool, 3)

    # -----------------------
    # PROFESSIONAL DASHBOARD UI
    # -----------------------
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("## 🧠 RESULT ANALYSIS")

        st.metric("👁 Blinks", blink)
        st.metric("❤️ Heart Rate", f"{bpm} BPM")
        st.metric("😴 Fatigue", fatigue)
        st.metric("😰 Stress", stress)
        st.metric("📊 Wellness Score", f"{int(wellness)}/100")

    with col2:
        st.markdown("## 💡 AI RECOMMENDATIONS")

        for r in recommendations:
            st.markdown(f"✔ {r}")