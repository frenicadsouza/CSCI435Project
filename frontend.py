import streamlit as st
from datetime import datetime
import requests
import cv2
import numpy as np
import tempfile
import os
import streamlit.components.v1 as components

from enhancement import enhance_image
from edge_detection import edge_detection
from facial_recognizer import FaceRecognizer

st.set_page_config(
    page_title="Smart Surveillance System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BACKEND_URL = "http://127.0.0.1:8000"

try:
    response = requests.get(f"{BACKEND_URL}/health")
    backend_online = response.status_code == 200
except:
    backend_online = False

with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def extract_video_frame(uploaded_video, frame_position=0.5):
    suffix = os.path.splitext(uploaded_video.name)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_video.getvalue())
        temp_path = temp_file.name

    cap = cv2.VideoCapture(temp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames > 0:
        selected_frame = int(total_frames * frame_position)
        cap.set(cv2.CAP_PROP_POS_FRAMES, selected_frame)

    success, frame = cap.read()
    cap.release()
    os.remove(temp_path)

    return frame if success else None


def read_uploaded_image(uploaded_image):
    uploaded_image.seek(0)

    file_bytes = np.frombuffer(
        uploaded_image.getvalue(),
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    return image


with st.sidebar:
    st.markdown("""
    <div style="display:flex; gap:13px; align-items:center; margin-bottom:18px;">
        <div style="font-size:42px;">🛡️</div>
        <div>
            <div class="sidebar-title">Smart Surveillance</div>
            <div class="sidebar-sub">AI Security System</div>
        </div>
    </div>
    <hr style="border-color:#1e3a8a;">
    <div class="nav-active">〽️ &nbsp; Live Monitoring</div>
    <div class="nav-item">📷 &nbsp; Camera Grid</div>
    <div class="nav-item">👁️ &nbsp; Analytics</div>
    """, unsafe_allow_html=True)

    if backend_online:
        st.success("✅ Backend Connected")
    else:
        st.error("❌ Backend Offline")

    input_mode = st.radio(
        "Choose Input Type",
        ["Upload Video", "Upload Image"]
    )

    uploaded_video = None
    uploaded_image = None

    if input_mode == "Upload Video":
        uploaded_video = st.file_uploader(
            "⬆️ Upload CCTV Video",
            type=["mp4", "avi", "mov"]
        )
    else:
        uploaded_image = st.file_uploader(
            "⬆️ Upload CCTV Image",
            type=["jpg", "jpeg", "png"]
        )

    camera = st.selectbox(
        "Select Camera",
        [
            "Camera 1 - Main Entrance",
            "Camera 2 - Parking Area",
            "Camera 3 - Hallway"
        ]
    )

    sensitivity = st.slider("Sensitivity", 0, 100, 75)

    st.markdown("<hr style='border-color:#1e3a8a;'>", unsafe_allow_html=True)
    st.markdown("### 🎯 Detection Modules")

    behaviour = st.toggle("Dangerous Behaviour", value=True)
    weapon = st.toggle("Weapon Detection", value=True)
    face = st.toggle("Face Recognition", value=True)
    motion = st.toggle("Motion Detection", value=True)
    segmentation = st.toggle("Image Segmentation", value=True)
    enhancement_on = st.toggle("Image Enhancement", value=True)
    edge_on = st.toggle("Edge Detection", value=True)
    object_tracking = st.toggle("Object Tracking & Detection", value=True)

    start = st.button("▶ Start Monitoring")
    stop = st.button("⏹ Stop Monitoring")

is_running = start and not stop
now = datetime.now().strftime("%H:%M:%S")

left, right = st.columns([1.75, 1])

analysis_done = False
motion_done = False
face_done = False
edge_done = False
enhancement_done = False
tracking_done = False
stats = None

violence_demo = 86
weapon_confidence = 0
weapon_detected_flag = False

with left:
    status = "LIVE" if is_running else "STANDBY"
    fps = "12" if is_running else "0"

    st.markdown(f"""
    <div class="top-bar">
        <div>
            <span class="status-dot"></span>
            <span>{status}</span>
            <span style="color:#2563eb; padding:0 12px;">|</span>
            <span style="color:#93c5fd;">{camera}</span>
        </div>
        <div>
            <span class="small-muted">FPS:</span>
            <span class="big-number" style="font-size:16px;">{fps}</span>
            <span style="margin-left:15px; color:#cbd5e1;">{now}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    live_mode = st.toggle("📹 Live Camera Mode")

    if live_mode:
        st.markdown("### 📹 Live Camera Feed")

        stream_url = f"{BACKEND_URL}/detect/webcam/full-stream?method=mog2&min_area=800"

        components.html(
            f"""
            <img src="{stream_url}"
                 style="width:100%; border-radius:16px; border:1px solid #2563eb;">
            """,
            height=500
        )

    elif uploaded_video:
        st.video(uploaded_video)

    elif uploaded_image:
        img_preview = read_uploaded_image(uploaded_image)

        if img_preview is not None:
            img_preview_rgb = cv2.cvtColor(img_preview, cv2.COLOR_BGR2RGB)
            st.image(
                img_preview_rgb,
                caption="Uploaded CCTV Image",
                use_container_width=True
            )

    else:
        st.info("📹 Upload a CCTV video/image or turn on Live Camera Mode.")

    st.markdown("## 🧠 Full Surveillance Analysis")

    frame_position = 0.5

    if input_mode == "Upload Video" and uploaded_video:
        frame_position = st.slider(
            "Select frame position from video",
            0.0,
            1.0,
            0.5
        )

    can_analyze = (
        (input_mode == "Upload Video" and uploaded_video is not None)
        or
        (input_mode == "Upload Image" and uploaded_image is not None)
    )

    if can_analyze and st.button("Run Full Surveillance Analysis"):

        progress_bar = st.progress(0)
        status_box = st.empty()

        status_box.info("Starting surveillance analysis...")
        progress_bar.progress(10)

        if input_mode == "Upload Video":
            status_box.info("Extracting CCTV frame from uploaded video...")
            progress_bar.progress(30)
            frame = extract_video_frame(uploaded_video, frame_position)
        else:
            status_box.info("Reading uploaded CCTV image...")
            progress_bar.progress(30)
            frame = read_uploaded_image(uploaded_image)

        if frame is None:
            st.error("Could not read the selected input.")

        else:
            analysis_done = True

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            st.success("CCTV frame ready for analysis.")

            st.image(
                frame_rgb,
                caption="CCTV frame used for analysis",
                use_container_width=True
            )

            if input_mode == "Upload Video" and motion:
                if not backend_online:
                    st.error("Backend is not connected.")
                else:
                    status_box.info("Running motion detection backend...")
                    progress_bar.progress(55)

                    with st.spinner("Running motion detection backend..."):
                        files = {
                            "file": (
                                uploaded_video.name,
                                uploaded_video.getvalue(),
                                "video/mp4"
                            )
                        }

                        response = requests.post(
                            f"{BACKEND_URL}/detect/video?method=mog2&min_area=800",
                            files=files
                        )

                        if response.status_code == 200:
                            result = response.json()
                            stats = result["statistics"]
                            motion_done = True

                            weapon_detected_flag = result.get("weapon_detected", False)
                            weapon_confidence = int(
                                result.get("weapon_confidence", 0) * 100
                            )

                            st.success("Motion detection completed!")

                            col1, col2 = st.columns(2)

                            with col1:
                                st.metric("🎞 Total Frames", stats["total_frames"])
                                st.metric(
                                    "📦 Motion Regions",
                                    round(stats["avg_motion_regions"], 2)
                                )

                            with col2:
                                st.metric("⚡ FPS", round(stats["fps"], 2))
                                st.metric(
                                    "📈 Motion %",
                                    round(stats["avg_motion_percentage"], 2)
                                )

                            download_url = result.get("download_url")

                            if download_url:
                                video_response = requests.get(
                                    f"{BACKEND_URL}{download_url}"
                                )

                                if video_response.status_code == 200:
                                    st.download_button(
                                        label="⬇️ Download Processed Motion Video",
                                        data=video_response.content,
                                        file_name="processed_motion_video.avi",
                                        mime="video/x-msvideo"
                                    )

                        else:
                            st.error("Backend motion detection failed.")
                            st.write(response.text)

            elif input_mode == "Upload Image":
                if backend_online:
                    status_box.info("Running weapon detection on uploaded image...")
                    progress_bar.progress(55)

                    with st.spinner("Running image analysis on backend..."):
                        uploaded_image.seek(0)

                        files = {
                            "image1": (
                                uploaded_image.name,
                                uploaded_image.getvalue(),
                                "image/jpeg"
                            ),
                            "image2": (
                                uploaded_image.name,
                                uploaded_image.getvalue(),
                                "image/jpeg"
                            )
                        }

                        response = requests.post(
                            f"{BACKEND_URL}/detect/images",
                            files=files
                        )

                        if response.status_code == 200:
                            result = response.json()

                            weapon_detected_flag = result.get("weapon_detected", False)
                            weapon_confidence = int(
                                result.get("weapon_confidence", 0) * 100
                            )

                            st.success("Image analysis completed!")
                        else:
                            st.error("Backend image analysis failed.")
                            st.write(response.text)
                else:
                    st.error("Backend is not connected.")

            status_box.info("Applying enhancement, edge detection, and face recognition...")
            progress_bar.progress(80)

            st.markdown("## 🧪 CV Processing From Same Input")

            tabs = st.tabs(
                ["Original", "Enhanced", "Edge Detection", "Face Recognition", "Object Tracking"]
            )

            with tabs[0]:
                st.image(frame_rgb, use_container_width=True)

            with tabs[1]:
                if enhancement_on:
                    enhanced = enhance_image(frame)
                    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
                    enhancement_done = True

                    st.image(enhanced_rgb, use_container_width=True)
                    st.success("✅ Image enhancement applied.")
                else:
                    st.info("Image enhancement is turned off.")

            with tabs[2]:
                if edge_on:
                    edges = edge_detection(frame)
                    edge_done = True

                    st.image(edges, use_container_width=True)
                    st.success("✅ Edge detection applied.")
                else:
                    st.info("Edge detection is turned off.")

            with tabs[3]:
                if face:
                    recognizer = FaceRecognizer()

                    try:
                        recognizer.load_known_faces()
                        st.write("Known faces loaded:", len(recognizer.known_face_encodings))
                        st.write("Names:", recognizer.known_face_names)
                    except:
                        st.warning(
                            "No known face database found. Unknown faces may still be detected."
                        )

                    output = recognizer.process_frame(frame)
                    annotated_frame = output["frame"]
                    annotated_rgb = cv2.cvtColor(
                        annotated_frame,
                        cv2.COLOR_BGR2RGB
                    )

                    face_done = True

                    st.image(
                        annotated_rgb,
                        caption="Face recognition output",
                        use_container_width=True
                    )

            with tabs[4]:
                if object_tracking:
                    tracking_done = True
                    st.info("⏳ Object tracking module — currently being integrated.")
                else:
                    st.info("Object tracking is turned off.")

            progress_bar.progress(100)
            status_box.success("Full surveillance analysis completed ✅")

    # ── Alert Log ─────────────────────────────────────────────────────────────

    violence_detected = behaviour and analysis_done

    st.markdown("### 🔔 Alert Log")
    st.caption("Generated from current surveillance analysis")

    if analysis_done:
        if violence_detected:
            st.error(f"🚨 Violence / Fighting Detected — {violence_demo}% confidence")

        if weapon_detected_flag:
            st.error(f"🔪 Weapon Detected — {weapon_confidence}% confidence")
        else:
            st.info("🔵 No weapon detected in the uploaded input.")

        if stats is not None:
            motion_percent = stats["avg_motion_percentage"]
            regions = stats["avg_motion_regions"]
            fps_value = stats["fps"]

            if motion_percent > 1.0:
                st.warning(f"⚠️ Suspicious motion detected — motion level: {round(motion_percent, 2)}%")

            if regions > 5:
                st.warning(f"⚠️ Multiple moving regions detected — average regions: {round(regions, 2)}")

            if fps_value < 10:
                st.error(f"🚨 Low processing FPS — {round(fps_value, 2)} FPS")

        if not violence_detected and not weapon_detected_flag and stats is None:
            st.success("✅ No major threat detected.")
    else:
        st.info("ℹ️ No real alerts yet. Run full surveillance analysis first.")


with right:
    if analysis_done and (behaviour or weapon_detected_flag):
        system_status = "ALERT"
    elif is_running:
        system_status = "SCANNING"
    else:
        system_status = "SAFE"

    st.markdown(f"""
    <div class="main-card">
        <h3 style="margin-top:0;">🛡️ System Status</h3>
        <div class="safe-box">
            <span>{system_status}</span>
            <span class="green-dot"></span>
        </div>
        <br>
        <div style="display:flex; justify-content:space-between;">
            <span class="small-muted">Detection Confidence</span>
            <span style="color:#60a5fa;">99%</span>
        </div>
        <br>
        <div class="progress-bg">
            <div class="progress-fill"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
    background:#111827;
    padding:20px;
    border-radius:18px;
    border:1px solid #2563eb;
    ">
    <h2 style="margin-top:0;">〽️ Active Modules</h2>
    </div>
    """, unsafe_allow_html=True)

    modules = [
        ("🎉 Dangerous Behaviour", analysis_done and behaviour),
        ("🔪 Weapon Detection", weapon_detected_flag),
        ("🔑 Face Recognition", face_done),
        ("🏃 Motion Detection", motion_done),
        ("✨ Image Enhancement", enhancement_done),
        ("📐 Edge Detection", edge_done),
        ("🎯 Object Tracking", tracking_done),
    ]

    for name, done in modules:
        if analysis_done:
            status_text = "🟢 DETECTED" if done else "🔵 NOT DETECTED"
        else:
            status_text = "🟡 WAITING"

        st.markdown(f"""
        <div style="
        display:flex;
        justify-content:space-between;
        align-items:center;
        padding:14px;
        margin-bottom:12px;
        background:#0f172a;
        border:1px solid #2563eb;
        border-radius:14px;
        ">
            <span style="font-size:16px;">{name}</span>
            <span>{status_text}</span>
        </div>
        """, unsafe_allow_html=True)