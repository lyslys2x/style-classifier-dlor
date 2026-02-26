import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO
import cv2
import tensorflow as tf


# Streamlit Config

st.set_page_config(
    page_title="Fashion Object Detection",
    page_icon="🍨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

import base64
from io import BytesIO

def img_to_base64(img):
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def draw_rounded_dashed_rect(img, pt1, pt2, color, thickness, r, d):
    x1, y1 = pt1
    x2, y2 = pt2

    # Helper to draw dashed lines
    def draw_dashed_line(surface, start, end, color, thickness, dash_length):
        dist = np.linalg.norm(np.array(start) - np.array(end))
        segments = int(dist // dash_length)
        for i in range(segments):
            if i % 2 == 0:
                s = (
                    int(start[0] + (end[0] - start[0]) * i / segments),
                    int(start[1] + (end[1] - start[1]) * i / segments)
                )
                e = (
                    int(start[0] + (end[0] - start[0]) * (i + 1) / segments),
                    int(start[1] + (end[1] - start[1]) * (i + 1) / segments)
                )
                cv2.line(surface, s, e, color, thickness)

    # 1. Draw dashed straight edges (offset by radius 'r')
    # Top
    draw_dashed_line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, d)
    # Bottom
    draw_dashed_line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, d)
    # Left
    draw_dashed_line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, d)
    # Right
    draw_dashed_line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, d)

    # 2. Draw Rounded Corners (Arcs)
    # Top Left
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
    # Top Right
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
    # Bottom Right
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
    # Bottom Left
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)

def preprocess(image, min_size=300):
    width, height = image.size
    
    # If both dimensions already >= min_size, do nothing
    if width >= min_size and height >= min_size:
        return image
    
    # Compute scaling factor
    scale_w = min_size / width
    scale_h = min_size / height
    scale_factor = max(scale_w, scale_h)
    
    new_width = int(width * scale_factor)
    new_height = int(height * scale_factor)
    
    return image.resize((new_width, new_height), Image.LANCZOS)

def add_lace_frame(base_image):
    # Load lace (must be transparent PNG)
    lace = Image.open("lace.png").convert("RGBA")

    # Decide how thick the border should be
    border_size = 180  # adjust if needed

    # Create larger canvas
    new_width = base_image.width + border_size * 2
    new_height = base_image.height + border_size * 2

    framed_image = Image.new("RGBA", (new_width, new_height))  # soft pink bg

    # Paste original image in center
    framed_image.paste(base_image, (border_size, border_size))

    # Resize lace to fit full frame
    lace_resized = lace.resize((new_width, new_height))

    # Overlay lace
    framed_image = Image.alpha_composite(framed_image.convert("RGBA"), lace_resized)

    return framed_image

# Animated Polka Dot Background

st.markdown("""
        <style>

        [data-testid="stHeader"] button:hover {
            border-color: #F4A6B8 !important;
            background-color: rgba(244, 166, 184, 0.1) !important;
        }
                        
        [data-testid="stHeader"] {
            background-color: rgba(0,0,0,0) !important; /* Makes the top bar transparent */
        }
                    
        [data-testid="stHeader"] [data-testid="stHeaderActionElements"] button,
        [data-testid="stHeader"] [data-baseweb="button"] {
            color: #5C3A21 !important;
        }
            
        /* BACKGROUND */
        [data-testid="stAppViewContainer"] {
            background-color: #FFF0F3 !important;
            overflow: hidden;
        }

        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: fixed;
            inset: -50%;
            background-image: radial-gradient(#F4A6B8 2px, transparent 2px);
            background-size: 30px 30px;
            transform: rotate(45deg);
            animation: floatDots 20s linear infinite;
            opacity: 0.5;
            z-index: 0;
            pointer-events: none;
        }

        @keyframes floatDots {
            from { transform: rotate(45deg) translateY(0px); }
            to { transform: rotate(45deg) translateY(-250px); }
        }
        
        
        [data-testid="stSidebarCollapseButton"] button svg {
            fill: #5C3A21 !important;
            color: #5C3A21 !important;
        }
        

        /* --- SIDEBAR --- */
        [data-testid="stSidebar"] {
            background-color: #FFF1E6 !important;
        }

        /* --- INFO BOX (st.info) --- */
        /* This targets the container, the icon, and the text */
        div[data-testid="stAlert"] {
            border : 1px solid #5C3A21 !important;
            border-radius: 8px;
        }
                    
        div[data-testid="stAlert"] div {
            background-color: #FFF1E6!important;
            color: #5C3A21 !important;
        }


        /* --- FILE UPLOADER (No more dark box) --- */
        /* Target the dropzone area */
        [data-testid="stFileUploaderDropzone"]{
            background: rgba(255, 241, 230, 0.9) !important;
            box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
            border: 2px solid #F4A6B8 !important;
            color: #5C3A21 !important;
        }

        /* Target the text inside the uploader */
        [data-testid="stFileUploaderDropzone"] div div {
            color: #5C3A21 !important;
        }

        /* Target the 'Browse Files' button specifically */
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #F4A6B8 !important;
            color: white !important;
            border: none !important;
        }

        /* --- TEXT COLORS --- */
        h1, h2, h3, h4, h5, h6, p, label, span {
            color: #5C3A21 !important;
        }

        /* --- PRIMARY BUTTONS --- */
        button[kind="primary"], button[data-baseweb="button"] {
            background-color: #F4A6B8 !important;
            color: white !important;
            border-radius: 12px !important;
        }
                    
        [data-testid="stFileUploader"] section small, 
        [data-testid="stFileUploader"] section span,
        [data-testid="stFileUploaderText"] {
            color: #5C3A21 !important;
        }
            
        img {
        border-radius: 20px;
        }
        [data-testid="stFileUploaderFile"] div svg{
            color: #5C3A21;
            }
            
        [data-testid="stFileUploaderDeleteBtn"] button{
            background-color: #F4A6B8 !important;
            height: 40px;
            width: 40px;
            border-radius: 40px;
            }
        [data-testid="stFileUploaderDeleteBtn"] button svg{
            color: #FFFFFF !important;
            }
        [data-testid="stFileUploaderFileName"] {
            color: #5C3A21 !important;
            font-weight: bold;
            }
        [data-testid="stMarkdownContainer"] p {
            color: #5C3A21 !important;
            font-size: 16px;
            font-weight: bold;
            padding-bottom: 8px;
            }
        

        /* Container for the image and the floating labels */
        .image-container {
            position: relative;
            display: inline-block;
            width: 100%;
        }

        /* The floating label card */
        .style-tag {
            position: absolute;
            width: 200px;
            background: rgba(255, 241, 230, 0.9);
            border: 2px solid #F4A6B8;
            border-radius: 10px;
            padding: 10px;
            color: #5C3A21;
            font-size: 14px;
            font-weight: bold;
            box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
            z-index: 10;
            pointer-events: none;
        }

        /* The arrow line pointing to the garment */
        .tag-arrow {
            position: absolute;
            height: 2px;
            background-color: #F4A6B8;
            transform-origin: left center;
            z-index: 5;
        }

        </style>""", unsafe_allow_html=True)


# Sidebar & Settings
st.markdown(
    "<h2 style='text-align: center; font-weight: bold;'>⊹₊˚‧︵‿₊୨ 🍨 Fashion Object Detection ᰔ୧₊‿︵‧˚₊⊹</h2>" \
    "<hr style='border: 1px solid #F4A6B8; border-radius: 12px; opacity: 0.9;'>",
    unsafe_allow_html=True
)

st.sidebar.header("⚙️ Settings")
confidence = st.sidebar.slider("YOLO Confidence Threshold", 0.1, 1.0, 0.4, 0.05)
# Load Models
@st.cache_resource
def load_yolo():
    return YOLO("yolo-test.pt")  # your YOLO model

@st.cache_resource
def load_tflite_model():
    interpreter = tf.lite.Interpreter(model_path="garment_style.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details

yolo_model = load_yolo()
tflite_interpreter, input_details, output_details = load_tflite_model()


# Upload Button Logic
if "uploaded" not in st.session_state:
    st.session_state.uploaded = False

label = "Upload your Image Here to Begin your Style Journey! ˚˖𓍢ִ໋🦢˚" if not st.session_state.uploaded else "Upload another image to continue your style journey! 🧸ྀི"
uploaded_file = st.file_uploader(label, type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.session_state.uploaded = True
    
    # Load Image
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)

    
    # YOLO Detection
    results = yolo_model(image_np, conf=confidence)

    padding = 20  # Pixels to add on all sides
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # This adds a solid background-colored border to the image
    # Using your background color: #FFF0F3 -> (243, 240, 255) in BGR
    bg_color = (243, 240, 255) 
    image_cv = cv2.copyMakeBorder(
        image_cv, 
        padding, padding, padding, padding, 
        cv2.BORDER_CONSTANT, 
        value=bg_color
    )

    for box in results[0].boxes:
        x1_orig, y1_orig, x2_orig, y2_orig = map(int, box.xyxy[0])
            
        # Shift coordinates by the padding amount
        x1, y1 = x1_orig + padding, y1_orig + padding
        x2, y2 = x2_orig + padding, y2_orig + padding
        cls_id = int(box.cls[0])
        conf_score = float(box.conf[0]) * 100
        label_name = yolo_model.names[cls_id].capitalize()

        
        # Crop Bounding Box
        crop_img = image_np[y1:y2, x1:x2]
        crop_pil = Image.fromarray(crop_img).resize((224,224))  # match TFLite input size
        crop_array = np.array(crop_pil, dtype=np.float32)
        crop_array = np.expand_dims(crop_array, axis=0)  # batch dimension

        
        # Run TFLite Classifier
        tflite_interpreter.set_tensor(input_details[0]['index'], crop_array)
        tflite_interpreter.invoke()
        output_data = tflite_interpreter.get_tensor(output_details[0]['index'])
        print("OUTPUT:", output_data)
        class_idx = np.argmax(output_data[0])
        print("CLASS IDX", class_idx)
        class_names = ['basic', 'coquette', 'elegant', 'fairycore', 'streetstyle', 'y2k']  # modify as needed
        class_name = class_names[class_idx].capitalize()
        conf_score_class = output_data[0][class_idx] * 100

        
        # Draw Bounding Box
        
        pink = (180,105,255)
        draw_rounded_dashed_rect(image_cv, (x1, y1), (x2, y2), pink, 2, r=15, d=10)


        # Convert back to RGB for Streamlit
        final_img = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        width, height = image.size

        # We will build a list of HTML elements for our tags
        html_tags = ""

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        
        # 1. Run your TFLite Classification logic here
        crop_img = np.array(image)[y1:y2, x1:x2]

        # We need to account for padding from lace border also (120)
        top_pct = (y1 / height) * 100
        left_pct = (x2 / width) * 100 + 10  # 2% offset to the right of the box

        # 3. Create the HTML for this specific detection
        # tag_id = f"tag-"
        html_tags += f"""
        <div class="style-tag" style="top: {top_pct}%; left: {left_pct}%;">
            <span style="font-size: 10px; opacity: 0.7;">GARMENT DETECTED</span><br>
            {label_name}<br>
            <span style="color: #F4A6B8;">.☘︎ ݁˖ {conf_score:.2f}% Confidence</span><br>
            <span style="font-size: 10px; opacity: 0.7;">STYLE DETECTED</span><br>
            {class_name}<br>
            <span style="color: #F4A6B8;">⋆˚꩜｡ {conf_score_class:.2f}% Confidence</span>
        </div>
        """

    
    # Display Image Centered
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        final_pil = Image.fromarray(final_img)
        final_pil = preprocess(final_pil, min_size=500)
        final_with_lace = add_lace_frame(final_pil)

        st.markdown(
            f"""
            <div class="image-container">
                <img src="data:image/png;base64,{img_to_base64(final_with_lace)}" style="width:100%">
                {html_tags}
            """,
            unsafe_allow_html=True
        )


else:
    st.info("Please upload an image to begin detection.")