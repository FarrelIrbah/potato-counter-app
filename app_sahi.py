"""
🥔 POTATO COUNTER dengan SAHI - Streamlit Web Application
Menggunakan Sliced Inference untuk deteksi kentang dense/bertumpuk

Author: Farrel
Project: Computer Vision - Potato Counter
Run: streamlit run app_sahi.py
"""

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import tempfile
import os
from datetime import datetime
from PIL import Image
import time
from collections import defaultdict

# SAHI imports
try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    SAHI_AVAILABLE = True
except ImportError:
    SAHI_AVAILABLE = False

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="🥔 Potato Counter + SAHI",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B35;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stProgress > div > div > div > div {
        background-color: #FF6B35;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown('<p class="main-header">🥔 Potato Counter + SAHI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Deteksi Kentang Dense dengan Sliced Inference | YOLOv11 + SAHI</p>', unsafe_allow_html=True)

# Check SAHI
if not SAHI_AVAILABLE:
    st.error("❌ SAHI tidak terinstall! Jalankan: `pip install sahi`")
    st.stop()

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.header("⚙️ Pengaturan")
    
    model_path = st.text_input("📁 Path Model", value="models/best.pt")
    
    if os.path.exists(model_path):
        st.success("✅ Model ditemukan!")
    else:
        st.error("❌ Model tidak ditemukan!")
    
    st.markdown("---")
    st.subheader("🔪 SAHI Settings")
    
    slice_size = st.slider("Slice Size (px)", 128, 640, 256, 32,
                          help="Ukuran potongan gambar. Lebih kecil = deteksi lebih detail tapi lebih lambat")
    
    overlap_ratio = st.slider("Overlap Ratio", 0.1, 0.5, 0.2, 0.05,
                             help="Overlap antar slice untuk mencegah objek terpotong")
    
    confidence = st.slider("Confidence", 0.1, 0.9, 0.25, 0.05)
    
    st.markdown("---")
    st.subheader("📏 Counting Settings")
    
    counting_mode = st.selectbox("Mode Counting", 
                                 ["Horizontal Line", "Vertical Line", "Region (Rectangle)"])
    
    if counting_mode in ["Horizontal Line", "Vertical Line"]:
        line_position = st.slider("Posisi Line (%)", 10, 90, 50)
    else:
        region_x = st.slider("Region X (%)", 10, 70, 20)
        region_y = st.slider("Region Y (%)", 10, 70, 20)
        region_width = st.slider("Region Width (%)", 20, 60, 40)
        region_height = st.slider("Region Height (%)", 20, 60, 40)
    
    st.markdown("---")
    st.info("""
    **💡 Tips SAHI:**
    - Slice kecil (256) = lebih detail
    - Slice besar (512) = lebih cepat
    - Overlap 0.2-0.3 optimal
    """)

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def run_sahi_detection(model, frame, slice_size, overlap_ratio, confidence):
    """Run SAHI sliced inference on a frame"""
    result = get_sliced_prediction(
        frame,
        model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        postprocess_class_agnostic=True,
        verbose=0
    )
    return result

def sahi_result_to_boxes(result):
    """Convert SAHI result to list of boxes"""
    boxes = []
    for pred in result.object_prediction_list:
        bbox = pred.bbox
        boxes.append({
            'x1': bbox.minx,
            'y1': bbox.miny,
            'x2': bbox.maxx,
            'y2': bbox.maxy,
            'conf': pred.score.value,
            'cx': (bbox.minx + bbox.maxx) / 2,
            'cy': (bbox.miny + bbox.maxy) / 2
        })
    return boxes

def check_line_crossing(prev_pos, curr_pos, line_pos, mode="horizontal"):
    """Check if object crossed the counting line"""
    if prev_pos is None or curr_pos is None:
        return None
    
    if mode == "horizontal":
        if prev_pos[1] < line_pos and curr_pos[1] >= line_pos:
            return "in"
        elif prev_pos[1] > line_pos and curr_pos[1] <= line_pos:
            return "out"
    else:
        if prev_pos[0] < line_pos and curr_pos[0] >= line_pos:
            return "in"
        elif prev_pos[0] > line_pos and curr_pos[0] <= line_pos:
            return "out"
    return None

def is_in_region(center, region):
    """Check if center point is inside the region"""
    x, y = center
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2

def draw_detections(frame, boxes, color=(0, 255, 0)):
    """Draw bounding boxes on frame"""
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = int(box['x1']), int(box['y1']), int(box['x2']), int(box['y2'])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{box['conf']:.2f}"
        cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame

def draw_overlay(frame, count, mode, w, h, line_pos=50, region_coords=None):
    """Draw counting overlay"""
    # Draw line/region
    if mode == "Horizontal Line":
        line_y = int(h * line_pos / 100)
        cv2.line(frame, (0, line_y), (w, line_y), (255, 0, 255), 3)
    elif mode == "Vertical Line":
        line_x = int(w * line_pos / 100)
        cv2.line(frame, (line_x, 0), (line_x, h), (255, 0, 255), 3)
    elif region_coords:
        x1, y1, x2, y2 = region_coords
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
    
    # Info panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (250, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    cv2.putText(frame, "POTATO COUNTER + SAHI", (20, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(frame, f"Detected: {count}", (20, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Mode: {mode[:15]}", (20, 85),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame

# =====================================================
# MAIN CONTENT
# =====================================================

tab1, tab2, tab3 = st.tabs(["📹 Video Counting", "🖼️ Image Detection", "📖 Info"])

# =====================================================
# TAB 1: VIDEO COUNTING
# =====================================================
with tab1:
    st.header("📹 Video Counting dengan SAHI")
    
    uploaded_video = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov', 'mkv'])
    
    if uploaded_video:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📹 Original")
            st.video(uploaded_video)
        
        with col2:
            st.subheader("⚙️ Settings")
            st.info(f"""
            **SAHI:** Slice={slice_size}px, Overlap={overlap_ratio}
            **Mode:** {counting_mode}
            **Confidence:** {confidence}
            """)
        
        if st.button("🚀 Mulai Counting!", type="primary", use_container_width=True):
            if not os.path.exists(model_path):
                st.error("❌ Model tidak ditemukan!")
            else:
                # Save temp files
                temp_input = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                temp_input.write(uploaded_video.read())
                temp_input.close()
                
                temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                temp_output.close()
                
                try:
                    with st.spinner("🔄 Loading SAHI model..."):
                        detection_model = AutoDetectionModel.from_pretrained(
                            model_type="ultralytics",
                            model_path=model_path,
                            confidence_threshold=confidence,
                            device="cpu"
                        )
                    
                    cap = cv2.VideoCapture(temp_input.name)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    
                    st.info(f"📹 Video: {w}x{h} @ {fps}fps | {total_frames} frames")
                    
                    # Setup counting
                    line_pos = 0
                    region_coords = None
                    if counting_mode == "Horizontal Line":
                        line_pos = int(h * line_position / 100)
                    elif counting_mode == "Vertical Line":
                        line_pos = int(w * line_position / 100)
                    else:
                        rx1 = int(w * region_x / 100)
                        ry1 = int(h * region_y / 100)
                        rx2 = rx1 + int(w * region_width / 100)
                        ry2 = ry1 + int(h * region_height / 100)
                        region_coords = (rx1, ry1, rx2, ry2)
                    
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(temp_output.name, fourcc, fps, (w, h))
                    
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    metrics_col = st.empty()
                    
                    frame_count = 0
                    total_detections = 0
                    counted_objects = set()
                    track_history = defaultdict(list)
                    in_count = 0
                    start_time = time.time()
                    
                    # Simple tracking with position matching
                    prev_boxes = []
                    next_id = 0
                    box_ids = {}
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        frame_count += 1
                        
                        # Run SAHI detection
                        result = run_sahi_detection(detection_model, frame, slice_size, overlap_ratio, confidence)
                        boxes = sahi_result_to_boxes(result)
                        
                        # Simple ID assignment based on position proximity
                        current_ids = {}
                        for box in boxes:
                            cx, cy = box['cx'], box['cy']
                            
                            # Find closest previous box
                            min_dist = float('inf')
                            matched_id = None
                            for prev_box in prev_boxes:
                                dist = ((cx - prev_box['cx'])**2 + (cy - prev_box['cy'])**2)**0.5
                                if dist < min_dist and dist < 50:  # threshold 50px
                                    min_dist = dist
                                    if id(prev_box) in box_ids:
                                        matched_id = box_ids[id(prev_box)]
                            
                            if matched_id is None:
                                matched_id = next_id
                                next_id += 1
                            
                            current_ids[id(box)] = matched_id
                            box['id'] = matched_id
                            
                            # Update track history
                            prev_pos = track_history[matched_id][-1] if track_history[matched_id] else None
                            curr_pos = (cx, cy)
                            track_history[matched_id].append(curr_pos)
                            
                            if len(track_history[matched_id]) > 30:
                                track_history[matched_id].pop(0)
                            
                            # Counting logic
                            if matched_id not in counted_objects:
                                if counting_mode == "Horizontal Line":
                                    crossing = check_line_crossing(prev_pos, curr_pos, line_pos, "horizontal")
                                    if crossing:
                                        in_count += 1
                                        counted_objects.add(matched_id)
                                elif counting_mode == "Vertical Line":
                                    crossing = check_line_crossing(prev_pos, curr_pos, line_pos, "vertical")
                                    if crossing:
                                        in_count += 1
                                        counted_objects.add(matched_id)
                                else:
                                    if is_in_region(curr_pos, region_coords):
                                        in_count += 1
                                        counted_objects.add(matched_id)
                        
                        box_ids = current_ids
                        prev_boxes = boxes
                        total_detections = len(boxes)
                        
                        # Draw
                        frame = draw_detections(frame, boxes)
                        frame = draw_overlay(frame, in_count, counting_mode, w, h,
                                           line_position if counting_mode != "Region (Rectangle)" else 50,
                                           region_coords)
                        
                        # Add detection count
                        cv2.putText(frame, f"Detections: {len(boxes)}", (w - 180, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        
                        writer.write(frame)
                        
                        # Update UI
                        progress = frame_count / total_frames
                        progress_bar.progress(progress)
                        
                        elapsed = time.time() - start_time
                        fps_actual = frame_count / elapsed if elapsed > 0 else 0
                        
                        status_text.text(f"Frame {frame_count}/{total_frames} | {fps_actual:.1f} FPS | Detections: {len(boxes)}")
                        
                        if frame_count % 5 == 0:
                            with metrics_col.container():
                                m1, m2, m3 = st.columns(3)
                                m1.metric("🔍 Current Detections", len(boxes))
                                m2.metric("📊 Total Counted", in_count)
                                m3.metric("⏱️ FPS", f"{fps_actual:.1f}")
                    
                    cap.release()
                    writer.release()
                    
                    st.success("✅ Selesai!")
                    
                    col1, col2 = st.columns(2)
                    col1.metric("📊 Total Counted", in_count)
                    col2.metric("⏱️ Waktu", f"{time.time() - start_time:.1f}s")
                    
                    st.video(temp_output.name)
                    
                    with open(temp_output.name, 'rb') as f:
                        st.download_button("📥 Download", f,
                                          f"potato_sahi_{datetime.now().strftime('%H%M%S')}.mp4",
                                          "video/mp4", use_container_width=True)
                
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    import traceback
                    st.code(traceback.format_exc())

# =====================================================
# TAB 2: IMAGE DETECTION
# =====================================================
with tab2:
    st.header("🖼️ Image Detection dengan SAHI")
    
    uploaded_image = st.file_uploader("Upload Gambar", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_image and os.path.exists(model_path):
        col1, col2 = st.columns(2)
        
        image = Image.open(uploaded_image)
        image_np = np.array(image)
        
        with col1:
            st.subheader("📷 Original")
            st.image(image, use_container_width=True)
        
        with col2:
            st.subheader("🔍 SAHI Detection")
            
            with st.spinner("🔄 Running SAHI..."):
                detection_model = AutoDetectionModel.from_pretrained(
                    model_type="ultralytics",
                    model_path=model_path,
                    confidence_threshold=confidence,
                    device="cpu"
                )
                
                result = run_sahi_detection(detection_model, image_np, slice_size, overlap_ratio, confidence)
                boxes = sahi_result_to_boxes(result)
                
                # Draw on image
                img_result = image_np.copy()
                img_result = draw_detections(img_result, boxes, (0, 255, 0))
                
                st.image(img_result, use_container_width=True)
                st.success(f"✅ Terdeteksi: **{len(boxes)}** kentang!")
                
                if boxes:
                    confs = [b['conf'] for b in boxes]
                    st.markdown(f"**Avg Conf:** {np.mean(confs):.2%} | **Min:** {np.min(confs):.2%} | **Max:** {np.max(confs):.2%}")

# =====================================================
# TAB 3: INFO
# =====================================================
with tab3:
    st.header("📖 Tentang SAHI")
    
    st.markdown("""
    ## 🔪 Apa itu SAHI?
    
    **SAHI (Slicing Aided Hyper Inference)** adalah teknik untuk mendeteksi objek kecil/dense dengan cara:
    
    1. **Memotong** gambar menjadi slice kecil
    2. **Mendeteksi** objek di setiap slice
    3. **Menggabungkan** hasil dari semua slice
    
    ## ⚙️ Parameter SAHI
    
    | Parameter | Deskripsi | Recommended |
    |-----------|-----------|-------------|
    | Slice Size | Ukuran potongan | 256-320 px |
    | Overlap | Tumpang tindih | 0.2-0.3 |
    
    ## 💡 Tips
    
    - **Slice kecil (256)** = deteksi lebih detail, tapi lebih lambat
    - **Slice besar (512)** = lebih cepat, tapi bisa miss objek kecil
    - **Overlap 0.2-0.3** biasanya optimal
    
    ## ⚠️ Limitasi
    
    - Lebih lambat dari deteksi biasa
    - Tracking sederhana (berdasarkan posisi)
    - Untuk hasil terbaik, tetap perlu re-train dengan dataset yang sesuai
    """)

st.markdown("---")
st.markdown("🥔 Potato Counter + SAHI | Computer Vision Project | 2024")
