# import streamlit as st
# import cv2
# import numpy as np
# import sys
# import os

# # Add the parent directory to the Python path so it can find the 'src' folder
# sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

# # Import your modules
# from src.detect import MicroplasticDetector
# from src.simulate_robot import SimulatedMicroplasticRobot

# st.set_page_config(page_title="Microplastic Detection", page_icon="🌊", layout="wide")

# st.title("🌊 Microplastic Detection from Water Imagery")

# detector = MicroplasticDetector()
# robot = SimulatedMicroplasticRobot()

# st.sidebar.header("Settings")
# conf_threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.4, 0.05)

# mode = st.radio("Mode", ["Image Upload", "Live Demo"])

# # if mode == "Image Upload":
# #     uploaded_file = st.file_uploader("Upload water image", type=["jpg", "jpeg", "png"])
# #     if uploaded_file is not None:
# #         file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
# #         image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

# #         result = detector.detect(image, conf_threshold)

# #         col1, col2 = st.columns(2)
# #         with col1:
# #             st.image(image, caption="Original", channels="BGR", use_column_width=True)
# #         with col2:
# #             st.image(result["annotated_image"], caption="Detections", channels="BGR", use_column_width=True)
        
# #         st.info(f"Detected {result['count']} microplastic(s)")
# #         robot.on_microplastic_detection(result["detections"])

# # ... (previous code above stays the same)

# if mode == "Image Upload":
#     uploaded_file = st.file_uploader("Upload water image", type=["jpg", "jpeg", "png"])
#     if uploaded_file is not None:
#         file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
#         image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

#         result = detector.detect(image, conf_threshold)

#         col1, col2 = st.columns(2)
#         with col1:
#             st.image(image, caption="Original", channels="BGR", use_column_width=True)
#         with col2:
#             st.image(result["annotated_image"], caption="Detections", channels="BGR", use_column_width=True)
        
#         # --- NEW LOGIC HERE ---
#         if result["count"] == 0:
#             # Display a green success message if the image is clean
#             st.success("✅ No microplastics detected! The water looks clean.")
#             st.balloons() # Optional: Adds a fun little animation when clean water is found!
#         else:
#             # Display a warning and trigger the robot if plastics are found
#             st.warning(f"⚠️ Detected {result['count']} microplastic(s)!")
#             robot.on_microplastic_detection(result["detections"])



# elif mode == "Live Demo":
#     num_images = st.slider("Number of images", 1, 10, 3)
#     # Generate mock images with random noise
#     mock_images = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(num_images)]
    
#     for img in mock_images:
#         result = detector.detect(img, conf_threshold)
#         robot.on_microplastic_detection(result["detections"])

#     if robot.logs:
#         import pandas as pd
#         df = pd.DataFrame(robot.logs)
#         st.dataframe(df)

#     st.success("Simulation complete!")




#-------------------------------------Latest Code-------------------------------------#

import streamlit as st
import cv2
import numpy as np
import sys
import os
import tempfile
import time
import pandas as pd

# Add parent directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.detect import MicroplasticDetector
from src.simulate_robot import SimulatedMicroplasticRobot

# Page configuration
st.set_page_config(
    page_title="Microplastic Detection System v2.0", 
    page_icon="🌊", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header with branding
st.title("🌊 **Microplastic Detection & Robot Control System**")
st.markdown("***AI-Powered Water Quality Monitoring | YOLOv8 + Real-time Analysis***")

# Initialize core systems
@st.cache_resource
def load_systems():
    detector = MicroplasticDetector()
    robot = SimulatedMicroplasticRobot()
    return detector, robot

detector, robot = load_systems()

# Sidebar - Professional controls
st.sidebar.header("⚙️ **Detection Controls**")
conf_threshold = st.sidebar.slider("🔍 Confidence Threshold", 0.1, 1.0, 0.4, 0.05)
show_details = st.sidebar.checkbox("📊 Show Detection Details", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("**🚀 Modes:**")
mode = st.sidebar.radio("Select Mode:", [
    "📷 Single Image", 
    "🎥 Video Analysis", 
    "🤖 Robot Patrol Demo",
    "📈 Performance Dashboard"
], index=0)

st.sidebar.markdown("---")
st.sidebar.caption("*Built with YOLOv8 + Streamlit*")

# Main content area
if mode == "📷 Single Image":
    st.header("📷 **Single Image Analysis**")
    st.markdown("*Upload water sample photos for instant microplastic detection*")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose water sample image", 
        type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
        help="Supports JPG, PNG, BMP, TIFF (Max 50MB)"
    )
    
    if uploaded_file is not None:
        # Image processing
        with st.spinner("🔍 **Analyzing image for microplastics...**"):
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            # Run YOLO detection
            result = detector.detect(image, conf_threshold)
        
        # Results layout
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="🌊 **Original Image**", 
                    channels="BGR", use_column_width=True)
        
        with col2:
            st.image(result["annotated_image"], caption="🎯 **Microplastics Detected**", 
                    channels="BGR", use_column_width=True)
        
        # Key metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Microplastics", result["count"])
        with col2:
            st.metric("Confidence", f"{conf_threshold:.0%}")
        with col3:
            st.metric("Total Scans", detector.detected_count)
        
        # Smart notifications
        if result["count"] == 0:
            st.success("🎉 **EXCELLENT!** No microplastics detected.")
            st.balloons()
            st.markdown("*Water quality meets safety standards*")
        else:
            st.error(f"⚠️ **CONTAMINATION ALERT** - {result['count']} microplastic(s) found!")
            robot.on_microplastic_detection(result["detections"])
            st.markdown("*Robot filtration system activated*")
        
        # Detailed detection table
        if show_details and result["detections"]:
            st.subheader("📍 **Detection Details**")
            details_df = []
            for i, d in enumerate(result["detections"], 1):
                details_df.append({
                    "ID": i,
                    "Confidence": f"{d['confidence']:.1%}",
                    "Size (px)": f"{d['bbox'][2]-d['bbox'][0]}×{d['bbox'][3]-d['bbox'][1]}",
                    "Position": f"({d['bbox'][0]:.0f},{d['bbox'][1]:.0f})"
                })
            
            import pandas as pd
            df = pd.DataFrame(details_df)
            st.dataframe(df, use_container_width=True)

elif mode == "🎥 Video Analysis":
    st.header("🎥 **Video Analysis**")
    st.markdown("*Process river footage, camera streams, or lab recordings*")
    
    # Video uploader
    uploaded_video = st.file_uploader(
        "Upload video file", 
        type=['mp4', 'avi', 'mov', 'mkv', 'm4v', 'webm'],
        help="River footage, lab recordings, drone video (Max 100MB)"
    )
    
    if uploaded_video is not None:
        # Video metadata
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        video_path = tfile.name
        tfile.close()
        
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        duration = frame_count / fps
        
        col1, col2, col3 = st.columns(3)
        with col1: st.metric("Duration", f"{duration:.1f}s")
        with col2: st.metric("Frames", f"{frame_count:,}")
        with col3: st.metric("FPS", f"{fps:.1f}")
        
        cap.release()
        
        # Process button
        if st.button("🚀 **ANALYZE VIDEO**", type="primary", use_container_width=True):
            with st.spinner("🎬 Processing video frames..."):
                cap = cv2.VideoCapture(video_path)
                
                progress_bar = st.progress(0)
                video_display = st.empty()
                
                total_detections = 0
                frame_num = 0
                
                # Process video (every 3rd frame for speed)
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # Detect every 3rd frame
                    if frame_num % 3 == 0:
                        result = detector.detect(frame, conf_threshold)
                        total_detections += result["count"]
                        robot.on_microplastic_detection(result["detections"])
                        display_frame = result["annotated_image"]
                    else:
                        display_frame = frame
                    
                    # Live preview
                    video_display.image(display_frame, channels="BGR", use_column_width=True)
                    progress_bar.progress(frame_num / frame_count)
                    frame_num += 1
                
                cap.release()
                os.unlink(video_path)
                
                # Final results
                st.success("✅ **Video analysis complete!**")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Microplastics", total_detections)
                    st.metric("Frames Analyzed", frame_num)
                with col2:
                    st.metric("Detection Rate", f"{total_detections/(frame_num/3):.1f}/frame")
                    st.metric("Contaminated %", f"{(total_detections/(frame_num/3))*100:.1f}%")

# elif mode == "🤖 Robot Patrol Demo":
#     st.header("🤖 **Autonomous Robot Patrol Simulation**")
#     st.markdown("*Simulates real river patrol mission with live decision making*")
    
#     col1, col2 = st.columns([1, 3])
#     with col1:
#         num_stops = st.slider("Patrol Stops", 3, 12, 6)
#         patrol_speed = st.slider("Patrol Speed", 0.5, 3.0, 1.0, 0.1)
    
#     # if st.button("🚁 **START PATROL MISSION**", type="primary", use_container_width=True):
#     #     st.info(f"🛸 **Patrol mission initialized** - {num_stops} stops at {patrol_speed}x speed")
        
#     #     # Generate patrol route
#     #     mock_images = [np.random.randint(50, 200, (480, 640, 3), dtype=np.uint8) 
#     #                   for _ in range(num_stops)]
        
#     #     mission_logs = []
        
#     #     for stop_num in range(num_stops):
#     #         with st.status(f"🛸 **Stop {stop_num+1}/{num_stops}: Scanning river section...**", 
#     #                       expanded=True):
                
#     #             # Simulate travel time
#     #             time.sleep(0.5 / patrol_speed)
                
#     #             # Run detection
#     #             result = detector.detect(mock_images[stop_num], conf_threshold)
#     #             robot.on_microplastic_detection(result["detections"])
                
#     #             # Live results
#     #             col1, col2 = st.columns(2)
#     #             with col1:
#     #                 st.image(mock_images[stop_num], caption=f"📷 Stop {stop_num+1} - Raw Feed",
#     #                         channels="BGR", use_container_width=True)
#     #             with col2:
#     #                 st.image(result["annotated_image"], caption=f"🎯 Stop {stop_num+1} - Analysis",
#     #                         channels="BGR", use_container_width=True)
                
#     #             # Stop summary
#     #             action = "🟢 Clean" if result["count"] == 0 else "🔴 Contaminated - Pump ON"
#     #             st.info(f"**Stop {stop_num+1}:** {result['count']} microplastics | {action}")
#     #             mission_logs.append({
#     #                 'Stop': stop_num+1,
#     #                 'Microplastics': result['count'],
#     #                 'Action': action,
#     #                 'Confidence': conf_threshold
#     #             })
        
#     #     # Mission complete
#     #     st.success("🎉 **PATROL MISSION COMPLETE**")
#     #     st.balloons()
        
#     #     # Mission report
#     #     st.subheader("📊 **Patrol Mission Report**")
#     #     import pandas as pd
#     #     df = pd.DataFrame(mission_logs)
#     #     st.dataframe(df, use_container_width=True)
        
#     #     total_contaminated = len([log for log in mission_logs if log['Microplastics'] > 0])
#     #     st.metric("Mission Success Rate", f"{(num_stops-total_contaminated)/num_stops*100:.0f}%")

#     if st.button("🚁 **START PATROL MISSION**", type="primary", use_container_width=True):
#         st.info(f"🛸 **Patrol mission initialized** - {num_stops} stops at {patrol_speed}x speed")
    
#     # ✅ FIXED: Use REAL demo images instead of random noise
#     demo_image_paths = [
#         "ui/demo_samples/clean1.jpg",      # Clean water
#         "ui/demo_samples/contaminated1.jpg", # Has plastics  
#         "ui/demo_samples/clean2.jpg",      # Clean water
#         "ui/demo_samples/contaminated2.jpg", # Has plastics
#     ]
    
#     # Extend list if more stops needed
#     demo_paths_extended = (demo_image_paths * (num_stops // 4 + 1))[:num_stops]
    
#     mission_logs = []
    
#     for stop_num, img_path in enumerate(demo_paths_extended):
#         with st.status(f"🛸 **Stop {stop_num+1}/{num_stops}: Scanning river section...**", 
#                       expanded=True):
            
#             # ✅ FIXED: Load REAL image + lower threshold = detections!
#             if os.path.exists(img_path):
#                 img = cv2.imread(img_path)
#                 result = detector.detect(img, conf_threshold)  # Lower threshold!
#             else:
#                 st.warning(f"❌ Demo image not found: {img_path}")
#                 # Fallback: create semi-realistic image
#                 img = np.random.randint(50, 180, (480, 640, 3), dtype=np.uint8)
#                 img[:, :, 1] += 30  # Add green tint for "water"
#                 result = detector.detect(img, conf_threshold)
            
#             robot.on_microplastic_detection(result["detections"])
            
#             # Live results
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.image(img, caption=f"📷 Stop {stop_num+1} - Raw Feed",
#                         channels="BGR", use_container_width=True)
#             with col2:
#                 st.image(result["annotated_image"], caption=f"🎯 Stop {stop_num+1} - Analysis",
#                         channels="BGR", use_container_width=True)
            
#             # Stop summary
#             action = "🟢 Clean" if result["count"] == 0 else f"🔴 Found {result['count']} - Pump ON"
#             st.info(f"**Stop {stop_num+1}:** {result['count']} microplastics | {action}")
#             mission_logs.append({
#                 'Stop': stop_num+1,
#                 'Microplastics': result['count'],
#                 'Action': action,
#                 'Confidence': conf_threshold
#             })
    
#     # Mission complete (rest stays same)
#     st.success("🎉 **PATROL MISSION COMPLETE**")
#     st.balloons()
    
#     st.subheader("📊 **Patrol Mission Report**")
#     import pandas as pd
#     df = pd.DataFrame(mission_logs)
#     st.dataframe(df, use_container_width=True)
    
#     total_contaminated = len([log for log in mission_logs if log['Microplastics'] > 0])
#     st.metric("Mission Success Rate", f"{(num_stops-total_contaminated)/num_stops*100:.0f}%")

elif mode == "🤖 Robot Patrol Demo":
    st.header("🤖 **Autonomous Robot Patrol Simulation**")
    st.markdown("*Simulates real river patrol mission with live decision making*")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        num_stops = st.slider("Patrol Stops", 3, 12, 6)
        patrol_speed = st.slider("Patrol Speed", 0.5, 3.0, 1.0, 0.1)
    
    if st.button("🚁 **START PATROL MISSION**", type="primary", use_container_width=True):
        st.info(f"🛸 **Using threshold: {conf_threshold:.2f}** - {num_stops} stops at {patrol_speed}x speed")
        
        # ✅ FIXED: Use REAL demo images
        demo_image_paths = [
            "ui/demo_samples/clean1.jpg",
            "ui/demo_samples/contaminated1.jpg", 
            "ui/demo_samples/clean2.jpg",
            "ui/demo_samples/contaminated2.jpg", 
        ]
        
        demo_paths_extended = (demo_image_paths * (num_stops // 4 + 1))[:num_stops]
        
        mission_logs = []
        
        for stop_num, img_path in enumerate(demo_paths_extended):
            with st.status(f"🛸 **Stop {stop_num+1}/{num_stops}: Scanning (threshold={conf_threshold:.2f})**", 
                          expanded=True):
                
                # Simulate travel time
                time.sleep(0.5 / patrol_speed)
                
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    result = detector.detect(img, conf_threshold)  # ✅ DYNAMIC THRESHOLD!
                else:
                    st.warning(f"❌ Demo image not found: {img_path}")
                    img = np.random.randint(50, 180, (480, 640, 3), dtype=np.uint8)
                    img[:, :, 1] += 30  # Green tint for water
                    result = detector.detect(img, conf_threshold)  # ✅ DYNAMIC THRESHOLD!
                
                robot.on_microplastic_detection(result["detections"])
                
                # Live results
                col1, col2 = st.columns(2)
                with col1:
                    st.image(img, caption=f"📷 Stop {stop_num+1} - Raw Feed",
                            channels="BGR", use_container_width=True)
                with col2:
                    st.image(result["annotated_image"], caption=f"🎯 Stop {stop_num+1} - {result['count']} detected @ {conf_threshold:.2f}",
                            channels="BGR", use_container_width=True)
                
                # Stop summary
                action = "🟢 Clean" if result["count"] == 0 else f"🔴 Found {result['count']} - Pump ON"
                st.info(f"**Stop {stop_num+1}:** {result['count']} microplastics | {action}")
                mission_logs.append({
                    'Stop': stop_num+1,
                    'Microplastics': result['count'],
                    'Action': action,
                    'Confidence': conf_threshold  # ✅ DYNAMIC!
                })
        
        # Mission complete
        st.success("🎉 **PATROL MISSION COMPLETE**")
        st.balloons()
        
        st.subheader("📊 **Patrol Mission Report**")
        df = pd.DataFrame(mission_logs)
        st.dataframe(df, use_container_width=True)
        
        total_contaminated = len([log for log in mission_logs if log['Microplastics'] > 0])
        st.metric("Mission Success Rate", f"{(num_stops-total_contaminated)/num_stops*100:.0f}%")

elif mode == "📈 Performance Dashboard":
    st.header("📈 **System Performance Dashboard**")
    st.markdown("*Real-time system metrics and historical analysis*")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Images Processed", detector.detected_count)
        st.metric("Robot Activations", len(robot.logs))
    with col2:
        st.metric("Current Threshold", f"{conf_threshold:.0%}")
        st.metric("Uptime", f"{time.time() - st.session_state.get('start_time', time.time()):.0f}s")

# Footer
st.markdown("---")
col1, col2 = st.columns([2, 1])
with col1:
    st.markdown("""
    **🌊 Microplastic Detection System v2.0**  
    *Powered by YOLOv8 Custom Model + Ultralytics*  
    *Academic Research & Environmental Monitoring*
    """)
with col2:
    st.info("✅ **Production Ready** | 🔄 **Real-time Processing** | 🎯 **Robot Integration**")