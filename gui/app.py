"""Gradio frontend for the Lab 2 random image classifier."""

import os

import gradio as gr
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = 90 


def classify_image(image_path: str | None) -> str:
    """Send the image to the backend /predict endpoint and return the class."""
    if image_path is None:
        return "Please upload an image."

    try:
        with open(image_path, "rb") as f:
            response = requests.post(
                f"{API_URL}/predict",
                files={"file": ("image.jpg", f, "image/jpeg")},
                timeout=TIMEOUT,
            )
        response.raise_for_status()
        data = response.json()
        return f"Predicted class: {data.get('predicted_class', 'unknown')}"
    except requests.exceptions.RequestException as exc:
        return f"Error calling API: {exc}"
    except (KeyError, ValueError) as exc:
        return f"Unexpected API response: {exc}"


demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="filepath", label="Upload an image"),
    outputs=gr.Textbox(label="Prediction"),
    title="Random Image Classifier (Lab 2)",
    description="Upload an image to get a random class prediction from the backend API.",
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )