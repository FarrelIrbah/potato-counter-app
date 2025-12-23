"""
🥔 POTATO COUNTER - Streamlit Web Application
Web interface untuk menghitung kentang dari video

Author: Farrel
Project: Computer Vision - Potato Counter
Run: streamlit run app.py
"""

import streamlit as st
from ultralytics import YOLO, solutions
import cv2
import numpy as np
import tempfile
import os
from datetime import datetime
from PIL import Image
import time

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="🥔 Potato Counter",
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
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B35;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e7f3ff;
        border: 1px solid #b8daff;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stProgress > div > div > div > div {
        background-color: #FF6B35;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown('<p class="main-header">🥔 Potato Counter</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Sistem Penghitung Kentang Otomatis dengan AI | YOLOv11 + Object Tracking</p>', unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.image("https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Reverse.svg", width=200)
    
    st.header("⚙️ Pengaturan")
    
    # Model path
    model_path = st.text_input(
        "📁 Path Model",
        value="models/best.pt",
        help="Path ke file model YOLOv11 (.pt)"
    )
    
    # Check model exists
    if os.path.exists(model_path):
        st.success("✅ Model ditemukan!")
    else:
        st.error("❌ Model tidak ditemukan!")
        st.info("💡 Pastikan file 'best.pt' ada di folder 'models/'")
    
    st.markdown("---")
    
    # Counting settings
    st.subheader("📏 Pengaturan Counting")
    
    # Counting Mode Selection
    counting_mode = st.selectbox(
        "🎯 Mode Counting",
        ["Horizontal Line", "Vertical Line", "Region (Rectangle)"],
        help="Pilih jenis counting: garis horizontal, vertikal, atau region persegi"
    )
    
    # Position slider based on mode
    if counting_mode == "Horizontal Line":
        line_position = st.slider(
            "Posisi Line (%)",
            min_value=10,
            max_value=90,
            value=50,
            help="Posisi garis horizontal dari atas frame"
        )
    elif counting_mode == "Vertical Line":
        line_position = st.slider(
            "Posisi Line (%)",
            min_value=10,
            max_value=90,
            value=50,
            help="Posisi garis vertikal dari kiri frame"
        )
    else:  # Region
        st.markdown("**📐 Region Settings:**")
        region_x = st.slider("Posisi X (%)", 10, 90, 30, help="Posisi horizontal region")
        region_y = st.slider("Posisi Y (%)", 10, 90, 30, help="Posisi vertikal region")
        region_width = st.slider("Lebar (%)", 10, 50, 40, help="Lebar region")
        region_height = st.slider("Tinggi (%)", 10, 50, 40, help="Tinggi region")
    
    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Minimum confidence untuk deteksi"
    )
    
    st.markdown("---")
    
    # Info
    st.subheader("ℹ️ Informasi")
    st.markdown("""
    **Mode Counting:**
    - **Horizontal Line**: Garis horizontal (↔️)
    - **Vertical Line**: Garis vertikal (↕️)  
    - **Region**: Area persegi untuk counting
    
    **Format Didukung:**
    - MP4, AVI, MOV, MKV
    
    **Teknologi:**
    - YOLOv11 Nano
    - Object Tracking
    - Ultralytics
    """)
    
    st.markdown("---")
    st.markdown("**Dibuat oleh:** Farrel")
    st.markdown("**Tugas:** Computer Vision")

# =====================================================
# MAIN CONTENT
# =====================================================

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📹 Video Upload", "🖼️ Image Detection", "📊 About", "📖 Documentation"])

# =====================================================
# TAB 1: VIDEO UPLOAD
# =====================================================
with tab1:
    st.header("📹 Video Counting")
    st.markdown("Upload video conveyor belt untuk menghitung kentang secara otomatis")
    
    # File uploader
    uploaded_video = st.file_uploader(
        "Pilih Video",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload video conveyor belt dengan kentang"
    )
    
    if uploaded_video is not None:
        # Create columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📹 Video Original")
            st.video(uploaded_video)
        
        with col2:
            st.subheader("⚙️ Settings Preview")
            
            # Show settings based on mode
            if counting_mode == "Region (Rectangle)":
                st.info(f"""
                **Mode:** {counting_mode}
                **Region:** X={region_x}%, Y={region_y}%, W={region_width}%, H={region_height}%
                **Confidence:** {confidence}
                **Model:** {model_path}
                """)
            else:
                st.info(f"""
                **Mode:** {counting_mode}
                **Line Position:** {line_position}%
                **Confidence:** {confidence}
                **Model:** {model_path}
                """)
            
            # Visualisasi preview
            st.markdown("**Preview Counting Zone:**")
            preview_height = 200
            preview_width = 300
            preview_img = np.ones((preview_height, preview_width, 3), dtype=np.uint8) * 50
            
            if counting_mode == "Horizontal Line":
                line_y_preview = int(preview_height * line_position / 100)
                cv2.line(preview_img, (0, line_y_preview), (preview_width, line_y_preview), (255, 0, 255), 2)
                cv2.putText(preview_img, "Counting Line", (10, line_y_preview - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                cv2.putText(preview_img, "IN", (preview_width//2 - 10, line_y_preview - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(preview_img, "OUT", (preview_width//2 - 15, line_y_preview + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                           
            elif counting_mode == "Vertical Line":
                line_x_preview = int(preview_width * line_position / 100)
                cv2.line(preview_img, (line_x_preview, 0), (line_x_preview, preview_height), (255, 0, 255), 2)
                cv2.putText(preview_img, "Line", (line_x_preview + 5, preview_height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                cv2.putText(preview_img, "IN", (line_x_preview - 40, preview_height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(preview_img, "OUT", (line_x_preview + 30, preview_height//2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                           
            else:  # Region
                x1 = int(preview_width * region_x / 100)
                y1 = int(preview_height * region_y / 100)
                x2 = x1 + int(preview_width * region_width / 100)
                y2 = y1 + int(preview_height * region_height / 100)
                
                # Draw filled rectangle with transparency
                overlay = preview_img.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), -1)
                cv2.addWeighted(overlay, 0.3, preview_img, 0.7, 0, preview_img)
                cv2.rectangle(preview_img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(preview_img, "COUNTING", (x1 + 5, y1 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(preview_img, "REGION", (x1 + 5, y1 + 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            st.image(preview_img, channels="BGR", use_container_width=True)
        
        # Process button
        st.markdown("---")
        
        if st.button("🚀 Mulai Counting!", type="primary", use_container_width=True):
            
            if not os.path.exists(model_path):
                st.error("❌ Model tidak ditemukan! Pastikan path model benar.")
            else:
                # Save uploaded video to temp file
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                tfile.write(uploaded_video.read())
                tfile.close()
                
                try:
                    # Load model
                    with st.spinner("🔄 Loading model..."):
                        model = YOLO(model_path)
                    
                    # Open video
                    cap = cv2.VideoCapture(tfile.name)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    
                    st.info(f"📹 Video: {w}x{h} @ {fps}fps | Total: {total_frames} frames | Mode: {counting_mode}")
                    
                    # Setup counting region based on mode
                    if counting_mode == "Horizontal Line":
                        line_y = int(h * line_position / 100)
                        region_points = [(0, line_y), (w, line_y)]
                    elif counting_mode == "Vertical Line":
                        line_x = int(w * line_position / 100)
                        region_points = [(line_x, 0), (line_x, h)]
                    else:  # Region (Rectangle)
                        x1 = int(w * region_x / 100)
                        y1 = int(h * region_y / 100)
                        x2 = x1 + int(w * region_width / 100)
                        y2 = y1 + int(h * region_height / 100)
                        region_points = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                    
                    # Output video
                    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
                    
                    # Initialize counter
                    counter = solutions.ObjectCounter(
                        show=False,
                        region=region_points,
                        model=model_path,
                        line_width=2,
                    )
                    
                    # Progress bar
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    metrics_placeholder = st.empty()
                    
                    frame_count = 0
                    start_time = time.time()
                    
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        frame_count += 1
                        
                        # Process
                        processed_frame = counter.count(frame)
                        
                        # Add custom overlay based on mode
                        if counting_mode == "Horizontal Line":
                            cv2.line(processed_frame, (0, line_y), (w, line_y), (255, 0, 255), 3)
                        elif counting_mode == "Vertical Line":
                            cv2.line(processed_frame, (line_x, 0), (line_x, h), (255, 0, 255), 3)
                        else:  # Region
                            overlay = processed_frame.copy()
                            cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 255), -1)
                            cv2.addWeighted(overlay, 0.2, processed_frame, 0.8, 0, processed_frame)
                            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                        
                        # Info overlay
                        overlay = processed_frame.copy()
                        cv2.rectangle(overlay, (10, 10), (220, 130), (0, 0, 0), -1)
                        cv2.addWeighted(overlay, 0.7, processed_frame, 0.3, 0, processed_frame)
                        
                        cv2.putText(processed_frame, "POTATO COUNTER", (20, 35),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                        cv2.putText(processed_frame, f"Mode: {counting_mode[:10]}", (20, 55),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                        cv2.putText(processed_frame, f"IN:  {counter.in_count}", (20, 80),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        cv2.putText(processed_frame, f"OUT: {counter.out_count}", (20, 105),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                        cv2.putText(processed_frame, f"TOTAL: {counter.in_count + counter.out_count}", (20, 125),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        
                        writer.write(processed_frame)
                        
                        # Update progress
                        progress = frame_count / total_frames
                        progress_bar.progress(progress)
                        
                        elapsed = time.time() - start_time
                        fps_actual = frame_count / elapsed if elapsed > 0 else 0
                        eta = (total_frames - frame_count) / fps_actual if fps_actual > 0 else 0
                        
                        status_text.text(f"Processing: {frame_count}/{total_frames} frames | {fps_actual:.1f} FPS | ETA: {eta:.0f}s")
                        
                        # Update metrics every 10 frames
                        if frame_count % 10 == 0:
                            with metrics_placeholder.container():
                                m1, m2, m3 = st.columns(3)
                                m1.metric("📥 IN", counter.in_count)
                                m2.metric("📤 OUT", counter.out_count)
                                m3.metric("📊 TOTAL", counter.in_count + counter.out_count)
                    
                    cap.release()
                    writer.release()
                    
                    # Final results
                    st.success("✅ Processing selesai!")
                    
                    # Final metrics
                    st.markdown("### 📊 Hasil Akhir")
                    col1, col2, col3 = st.columns(3)
                    col1.metric("📥 Masuk (IN)", counter.in_count, delta=None)
                    col2.metric("📤 Keluar (OUT)", counter.out_count, delta=None)
                    col3.metric("📊 TOTAL", counter.in_count + counter.out_count, delta=None)
                    
                    # Processing stats
                    total_time = time.time() - start_time
                    st.info(f"⏱️ Total waktu: {total_time:.1f} detik | Average: {frame_count/total_time:.1f} FPS")
                    
                    # Output video
                    st.markdown("### 🎬 Video Hasil")
                    st.video(output_path)
                    
                    # Download button
                    with open(output_path, 'rb') as f:
                        st.download_button(
                            label="📥 Download Video Hasil",
                            data=f,
                            file_name=f"potato_counted_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    raise
                
                finally:
                    # Cleanup temp file
                    if os.path.exists(tfile.name):
                        os.unlink(tfile.name)
    
    else:
        # No video uploaded - show sample
        st.markdown("---")
        st.markdown("### 💡 Contoh Penggunaan")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**1️⃣ Upload Video**")
            st.markdown("Upload video conveyor belt dengan kentang")
        with col2:
            st.markdown("**2️⃣ Pilih Mode & Atur**")
            st.markdown("Pilih mode counting (Line/Region)")
        with col3:
            st.markdown("**3️⃣ Mulai Counting**")
            st.markdown("Klik tombol dan tunggu hasilnya")

# =====================================================
# TAB 2: IMAGE DETECTION
# =====================================================
with tab2:
    st.header("🖼️ Image Detection")
    st.markdown("Upload gambar untuk mendeteksi kentang")
    
    uploaded_image = st.file_uploader(
        "Pilih Gambar",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload gambar dengan kentang"
    )
    
    if uploaded_image is not None:
        col1, col2 = st.columns(2)
        
        # Load image
        image = Image.open(uploaded_image)
        image_np = np.array(image)
        
        with col1:
            st.subheader("📷 Gambar Original")
            st.image(image, use_container_width=True)
        
        with col2:
            st.subheader("🔍 Hasil Deteksi")
            
            if os.path.exists(model_path):
                with st.spinner("🔄 Detecting..."):
                    model = YOLO(model_path)
                    results = model.predict(image_np, conf=confidence, verbose=False)
                    
                    # Plot results
                    annotated = results[0].plot()
                    st.image(annotated, channels="BGR", use_container_width=True)
                    
                    # Stats
                    num_detections = len(results[0].boxes)
                    st.success(f"✅ Terdeteksi: **{num_detections}** kentang")
                    
                    # Confidence scores
                    if num_detections > 0:
                        confidences = results[0].boxes.conf.cpu().numpy()
                        st.markdown(f"**Avg Confidence:** {np.mean(confidences):.2%}")
                        st.markdown(f"**Min:** {np.min(confidences):.2%} | **Max:** {np.max(confidences):.2%}")
            else:
                st.error("❌ Model tidak ditemukan!")

# =====================================================
# TAB 3: ABOUT
# =====================================================
with tab3:
    st.header("📊 Tentang Aplikasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🥔 Potato Counter
        
        Sistem penghitung kentang otomatis menggunakan teknologi Computer Vision 
        dan Deep Learning untuk industri pengolahan makanan.
        
        ### 🎯 Fitur Utama
        
        - ✅ **Real-time Detection** - Deteksi kentang secara real-time
        - ✅ **Object Tracking** - Melacak setiap kentang dengan ID unik
        - ✅ **Counting Line** - Menghitung kentang yang melewati garis
        - ✅ **Video Processing** - Proses video conveyor belt
        - ✅ **Web Interface** - Antarmuka web yang mudah digunakan
        
        ### 🏭 Aplikasi Industri
        
        - Industri pengolahan kentang
        - Quality control
        - Inventory management
        - Production monitoring
        """)
    
    with col2:
        st.markdown("""
        ### 🔧 Teknologi
        
        | Komponen | Teknologi |
        |----------|-----------|
        | Model | YOLOv11 Nano |
        | Framework | Ultralytics |
        | Tracking | ByteTrack |
        | Web App | Streamlit |
        | Language | Python |
        
        ### 📈 Performa Model
        
        | Metric | Value |
        |--------|-------|
        | Precision | 99.5% |
        | Recall | 100% |
        | mAP50 | 99.5% |
        | mAP50-95 | 97.7% |
        | Speed | ~8ms/frame |
        
        ### 👨‍💻 Developer
        
        **Nama:** Farrel  
        **Project:** Computer Vision Assignment  
        **University:** UNDIP  
        """)

# =====================================================
# TAB 4: DOCUMENTATION
# =====================================================
with tab4:
    st.header("📖 Dokumentasi")
    
    st.markdown("""
    ## 🚀 Cara Menjalankan Aplikasi
    
    ### 1. Install Dependencies
    ```bash
    pip install -r requirements.txt
    ```
    
    ### 2. Pastikan Model Ada
    ```
    potato-counter-app/
    └── models/
        └── best.pt  ← Taruh model di sini
    ```
    
    ### 3. Jalankan Aplikasi
    ```bash
    streamlit run app.py
    ```
    
    ### 4. Buka Browser
    ```
    http://localhost:8501
    ```
    
    ---
    
    ## 📹 Mode Counting Video
    
    1. Upload video conveyor belt (MP4, AVI, MOV, MKV)
    2. Atur posisi counting line di sidebar
    3. Klik "Mulai Counting"
    4. Tunggu proses selesai
    5. Download video hasil
    
    ---
    
    ## 🖼️ Mode Deteksi Gambar
    
    1. Pilih tab "Image Detection"
    2. Upload gambar (JPG, PNG)
    3. Hasil deteksi akan ditampilkan otomatis
    
    ---
    
    ## ⚙️ Pengaturan
    
    | Parameter | Deskripsi | Default |
    |-----------|-----------|---------|
    | Line Position | Posisi garis counting (%) | 50% |
    | Confidence | Minimum confidence deteksi | 0.25 |
    | Model Path | Path ke file model | models/best.pt |
    
    ---
    
    ## 🎯 Tips untuk Hasil Terbaik
    
    1. **Video Quality** - Gunakan video dengan resolusi minimal 480p
    2. **Lighting** - Pastikan pencahayaan cukup dan merata
    3. **Camera Angle** - Posisi kamera tegak lurus dengan conveyor
    4. **Line Position** - Sesuaikan posisi line dengan arah gerakan kentang
    5. **Confidence** - Turunkan confidence jika ada kentang tidak terdeteksi
    """)

# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>🥔 Potato Counter | Computer Vision Project | 2024</p>
        <p>Powered by YOLOv11 + Ultralytics + Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)
