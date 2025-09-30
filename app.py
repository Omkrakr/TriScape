import streamlit as st
from PIL import Image
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image
import requests
from io import BytesIO
import os

# Optional: Real-ESRGAN for upscaling
try:
    from realesrgan import RealESRGAN
    REAL_ESRGAN_AVAILABLE = True
except ImportError:
    REAL_ESRGAN_AVAILABLE = False

# Constants
HF_TOKEN = st.secrets.get("HF_TOKEN", "")  # Put your HuggingFace token in Streamlit secrets or replace here
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Locations and prompts
LOCATIONS = {
    "Mumbai Bandra-Worli Sea Link": [
        "Bandra Worli Sea Link during monsoon, cinematic lighting",
        "Bandra Worli Sea Link at sunset, dramatic clouds"
    ],
    "Rajasthan Hawa Mahal": [
        "Rajasthan Hawa Mahal, golden hour, intricate architecture",
        "Rajasthan Hawa Mahal, morning light, vibrant colors"
    ],
    "Nagpur Rainforest": [
        "Nagpur rainforest, misty morning, lush greenery",
        "Nagpur rainforest, afternoon sunlight, dense foliage"
    ]
}

ANGLES = {
    "Angle A": "aerial shot",
    "Angle B": "front angle",
    "Angle C": "side perspective"
}

# Cache model loading for performance
@st.cache_resource(show_spinner=False)
def load_models():
    # Load ControlNet for reference-based conditioning
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16, use_auth_token=HF_TOKEN
    )
    # Load SDXL img2img pipeline
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-img2img",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        use_auth_token=HF_TOKEN,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_xformers_memory_efficient_attention()
    pipe.to(DEVICE)
    return pipe

# Optional: Load Real-ESRGAN for upscaling
@st.cache_resource(show_spinner=False)
def load_upscaler():
    if not REAL_ESRGAN_AVAILABLE:
        return None
    upscaler = RealESRGAN(device=DEVICE, scale=2)
    upscaler.load_weights('RealESRGAN_x2.pth')
    return upscaler

# Function to preprocess uploaded image for ControlNet (Canny edge detection)
def preprocess_reference_image(image: Image.Image) -> Image.Image:
    import cv2
    import numpy as np

    image = image.convert("RGB")
    img = np.array(image)
    img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(img_gray, 100, 200)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    edges_img = Image.fromarray(edges)
    return edges_img

# Generate images function
def generate_images(pipe, ref_img, location, upscaler=None):
    results = []
    ref_processed = preprocess_reference_image(ref_img).resize((512, 512))
    ref_img = ref_img.resize((512, 512))

    for output_idx, base_prompt in enumerate(LOCATIONS[location]):
        for angle_name, angle_desc in ANGLES.items():
            prompt = f"{base_prompt}, {angle_desc}, photorealistic, high resolution, detailed background"
            # Guidance scale and strength can be tuned
            generator = torch.Generator(device=DEVICE).manual_seed(42 + output_idx * 10)
            image = pipe(
                prompt=prompt,
                image=ref_img,
                control_image=ref_processed,
                strength=0.7,
                guidance_scale=9.0,
                num_inference_steps=30,
                generator=generator,
            ).images[0]

            # Optional upscaling
            if upscaler:
                image = upscaler.enhance(image)

            results.append({
                "location": location,
                "output_set": output_idx + 1,
                "angle": angle_name,
                "image": image
            })
    return results

# Streamlit UI
st.set_page_config(page_title="AI Location Image Generator", layout="wide", page_icon="🌄")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .block-container {
        padding: 2rem 3rem 2rem 3rem;
    }
    .title {
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        color: #fff;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .subtitle {
        font-size: 1.25rem;
        font-weight: 400;
        margin-bottom: 2rem;
        color: #ddd;
        text-align: center;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">AI Location Image Generator</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Generate photorealistic images with multiple angles using open-source AI models</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Upload Reference Image")
    uploaded_file = st.file_uploader("Upload a clear reference image (JPEG/PNG)", type=["jpg", "jpeg", "png"])
    st.markdown("---")
    st.header("Select Location")
    location = st.selectbox("Choose a location", list(LOCATIONS.keys()))
    st.markdown("---")
    use_upscale = False
    if REAL_ESRGAN_AVAILABLE:
        use_upscale = st.checkbox("Enable Real-ESRGAN Upscaling (2x)", value=True)
    else:
        st.info("Install 'realesrgan' package to enable upscaling.")

    st.markdown("---")
    generate_btn = st.button("Generate Images")

if not uploaded_file:
    st.warning("Please upload a reference image to start.")
    st.stop()

try:
    ref_image = Image.open(uploaded_file).convert("RGB")
except Exception as e:
    st.error(f"Error loading image: {e}")
    st.stop()

if generate_btn:
    with st.spinner("Loading models..."):
        pipe = load_models()
        upscaler = load_upscaler() if use_upscale else None

    st.success("Models loaded successfully!")

    with st.spinner("Generating images... This may take a few minutes."):
        images = generate_images(pipe, ref_image, location, upscaler)

    st.success(f"Generated {len(images)} images for {location}!")

    # Display images in grid: 2 output sets × 3 angles each
    for output_set in [1, 2]:
        st.markdown(f"### Output Set {output_set} for {location}")
        cols = st.columns(3)
        for idx, angle in enumerate(["Angle A", "Angle B", "Angle C"]):
            img_data = next(img for img in images if img["output_set"] == output_set and img["angle"] == angle)
            with cols[idx]:
                st.image(img_data["image"], caption=f"{angle}", use_column_width=True)

else:
    st.info("Upload a reference image and select a location, then click 'Generate Images'.")

# Footer
st.markdown(
    """
    <hr style="border:1px solid #555;">
    <p style="text-align:center; color:#bbb; font-size:0.9rem;">
    Developed by BLACKBOX.AI Assistant | Powered by Stable Diffusion XL & ControlNet | Open-Source Models Only
    </p>
    """,
    unsafe_allow_html=True,
)
