#!/usr/bin/env python3
"""
Streamlit Web UI for Cross-Domain Image Colorization System.
Run with:
  streamlit run web_app.py
"""

import sys
import os
import io

import numpy as np
import cv2
from PIL import Image
import streamlit as st

# Add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.sketch_colorizer import SketchColorizer
from models.grayscale_colorizer import GrayscaleColorizer
from models.infrared_colorizer import InfraredColorizer
from utils.image_processing import load_image, save_image


@st.cache_resource
def get_models():
	return {
		"grayscale": GrayscaleColorizer(),
		"sketch": SketchColorizer(),
		"infrared": InfraredColorizer(),
	}


def np_to_pil(img: np.ndarray) -> Image.Image:
	if img is None:
		return None
	if len(img.shape) == 2:
		return Image.fromarray(img, mode="L").convert("RGB")
	return Image.fromarray(img)


def pil_to_np(pil_img: Image.Image) -> np.ndarray:
	arr = np.array(pil_img.convert("RGB"))
	return arr


def main():
	st.set_page_config(page_title="Cross-Domain Image Colorization", layout="wide")
	st.title("Cross-Domain Image Colorization")
	st.caption("Web UI - Upload an image, choose a domain, and colorize in the browser")

	models = get_models()

	with st.sidebar:
		st.header("Controls")
		domain = st.selectbox("Domain", ["grayscale", "sketch", "infrared"], index=0)
		st.markdown("---")
		st.subheader("Basic Parameters")
		contrast = st.slider("Contrast Enhancement", 0.5, 3.0, 1.2, 0.05)
		brightness = st.slider("Brightness Adjustment", -50, 50, 0, 1)
		saturation = st.slider("Saturation Enhancement", 0.5, 3.0, 1.3, 0.05)
		smoothness = st.slider("Smoothness", 0.0, 1.0, 0.3, 0.05)
		hist_eq = st.checkbox("Use Histogram Equalization", True)

		if domain == "grayscale":
			style = st.selectbox("Color Style", ["natural", "vintage", "vibrant"], index=0)
			temp = st.selectbox("Color Temperature", ["warm", "cool", "neutral"], index=0)
		elif domain == "sketch":
			color_intensity = st.slider("Color Intensity", 0.1, 2.0, 0.8, 0.05)
			use_edges = st.checkbox("Use Edge Detection", True)
		elif domain == "infrared":
			scheme = st.selectbox("False Color Scheme", ["standard", "enhanced", "custom"], index=0)
			enhance_feat = st.checkbox("Enhance Features", True)

	st.markdown("---")
	uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "tiff", "tif"]) 

	col1, col2 = st.columns(2)
	original_np = None
	processed_np = None

	if uploaded is not None:
		img = Image.open(uploaded)
		original_np = pil_to_np(img)
		with col1:
			st.subheader("Original")
			st.image(img, use_column_width=True)

		# Configure model params
		params = {
			"contrast_enhancement": float(contrast),
			"brightness_adjustment": int(brightness),
			"saturation_enhancement": float(saturation),
			"smoothness": float(smoothness),
			"use_histogram_equalization": bool(hist_eq),
		}
		if domain == "grayscale":
			params.update({"color_style": style, "color_temperature": temp})
		elif domain == "sketch":
			params.update({"color_intensity": float(color_intensity), "use_edge_detection": bool(use_edges)})
		elif domain == "infrared":
			params.update({"false_color_scheme": scheme, "enhance_features": bool(enhance_feat)})

		model = models[domain]
		model.set_parameters(params)

		with st.spinner("Colorizing..."):
			processed_np = model.process(original_np)
			processed_pil = np_to_pil(processed_np)

		with col2:
			st.subheader("Colorized")
			st.image(processed_pil, use_column_width=True)

		st.markdown("---")
		# Download button
		buf = io.BytesIO()
		processed_pil.save(buf, format="PNG")
		st.download_button("Download colorized PNG", data=buf.getvalue(), file_name="colorized.png", mime="image/png")

	else:
		st.info("Upload an image to begin.")


if __name__ == "__main__":
	main()
