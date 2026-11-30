
import os
import cv2
import numpy as np
import tensorflow as tf
import gradio as gr

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "best_siamese_model.keras"
)

THRESHOLD = 0.5603406813627255


# ==========================================
# CUSTOM DISTANCE LAYER
# ==========================================

class EuclideanDistance(tf.keras.layers.Layer):

    def call(self, inputs):
        embedding1, embedding2 = inputs

        distance = tf.sqrt(
            tf.maximum(
                tf.reduce_sum(
                    tf.square(embedding1 - embedding2),
                    axis=1,
                    keepdims=True
                ),
                tf.keras.backend.epsilon()
            )
        )

        return distance


def contrastive_loss(y_true, y_pred):

    margin = 1.0
    y_true = tf.cast(
        tf.reshape(y_true, (-1, 1)),
        y_pred.dtype
    )

    positive_loss = y_true * tf.square(y_pred)

    negative_loss = (
        (1 - y_true) *
        tf.square(tf.maximum(margin - y_pred, 0))
    )

    return tf.reduce_mean(positive_loss + negative_loss)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

best_model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "EuclideanDistance": EuclideanDistance,
        "contrastive_loss": contrastive_loss
    },
    compile=False
)

print("SignatureAI model loaded successfully!")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_signature(image_path):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to read signature image.")

    height, width = image.shape

    scale = min(128 / width, 128 / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full((128, 128), 255, dtype=np.uint8)

    x_offset = (128 - new_width) // 2
    y_offset = (128 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = image

    image = canvas.astype("float32") / 255.0

    image = np.expand_dims(image, axis=-1)

    return image


# ==========================================
# SIGNATURE PREDICTION
# ==========================================

def predict_signature(image1_path, image2_path):

    image1 = preprocess_signature(image1_path)
    image2 = preprocess_signature(image2_path)

    image1 = np.expand_dims(image1, axis=0)
    image2 = np.expand_dims(image2, axis=0)

    distance = best_model.predict(
        [image1, image2],
        verbose=0
    )[0][0]

    if distance <= THRESHOLD:
        prediction = "GENUINE - SAME WRITER"
    else:
        prediction = "FORGED / DIFFERENT WRITER"

    return prediction, float(distance)


# ==========================================
# VERIFICATION FUNCTION
# ==========================================

def verify_signatures(image1, image2):

    if image1 is None or image2 is None:
        return (
            "<div class='warning'>"
            "Please upload both signature images."
            "</div>",
            None
        )

    try:

        prediction, distance = predict_signature(
            image1,
            image2
        )

        if prediction == "GENUINE - SAME WRITER":

            result = """
            <div class="result-box genuine">
                <div class="result-icon">✓</div>
                <div class="result-heading">GENUINE SIGNATURE</div>
                <div class="result-subtitle">
                    Predicted genuine match.
                </div>
                <div class="result-status">
                    VERIFICATION PASSED
                </div>
            </div>
            """

        else:

            result = """
            <div class="result-box forged">
                <div class="result-icon">✕</div>
                <div class="result-heading">
                    FORGED / DIFFERENT
                </div>
                <div class="result-subtitle">
                    Predicted non-genuine match.
                </div>
                <div class="result-status">
                    VERIFICATION FAILED
                </div>
            </div>
            """

        return result, round(distance, 4)

    except Exception as error:

        return (
            f"<div class='warning'>Error: {str(error)}</div>",
            None
        )


# ==========================================
# PROFESSIONAL DESIGN
# ==========================================

custom_css = """

.gradio-container {
    background: #080f1f !important;
    color: #f1f5f9 !important;
}

.main-wrap {
    max-width: 1100px !important;
    margin: auto !important;
}

.hero {
    text-align: center;
    padding: 35px 15px;
    background: linear-gradient(135deg,#111d38,#172554);
    border: 1px solid #263b63;
    border-radius: 22px;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
}

.hero p {
    color: #a9b9d3;
}

.model-tag {
    display: inline-block;
    background: #263b63;
    color: #a5c8ff;
    border-radius: 30px;
    padding: 8px 15px;
    font-size: 12px;
}

.upload-card {
    background: #111c32;
    border: 1px solid #263957;
    border-radius: 16px;
    padding: 12px;
}

.verify-btn {
    background: linear-gradient(90deg,#2563eb,#7c3aed) !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    min-height: 52px !important;
}

.result-box {
    text-align: center;
    border-radius: 16px;
    padding: 25px;
    border: 1px solid;
}

.genuine {
    background: #092b25;
    border-color: #16866b;
}

.forged {
    background: #32171e;
    border-color: #b64a5b;
}

.result-icon {
    font-size: 38px;
    font-weight: 800;
}

.genuine .result-heading,
.genuine .result-icon {
    color: #4adeb3;
}

.forged .result-heading,
.forged .result-icon {
    color: #fb7185;
}

.result-heading {
    font-size: 23px;
    font-weight: 800;
    margin: 10px;
}

.result-subtitle {
    color: #cbd5e1;
}

.result-status {
    display: inline-block;
    margin-top: 15px;
    padding: 8px 15px;
    border-radius: 30px;
    background: #ffffff12;
    color: #e2e8f0;
    font-size: 11px;
}

.warning {
    padding: 20px;
    border-radius: 12px;
    background: #332817;
    color: #fcd98b;
}

.footer {
    text-align: center;
    color: #71829e;
    padding: 25px;
    font-size: 12px;
}

"""


# ==========================================
# BUILD GRADIO APPLICATION
# ==========================================

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="purple",
        neutral_hue="slate"
    ),
    css=custom_css,
    title="SignatureAI | Verification System"
) as demo:

    with gr.Column(elem_classes=["main-wrap"]):

        gr.HTML("""
        <div class="hero">
            <h1>✍️ SignatureAI</h1>
            <p>
                AI-Powered Offline Handwritten Signature Verification
            </p>
            <div class="model-tag">
                SIAMESE CNN • CONTRASTIVE LOSS
            </div>
        </div>
        """)

        gr.Markdown("### 📂 Upload Signature Samples")

        with gr.Row(equal_height=True):

            with gr.Column(elem_classes=["upload-card"]):
                gr.Markdown("### Signature A")

                image1 = gr.Image(
                    type="filepath",
                    label="First Signature",
                    height=260
                )

            with gr.Column(elem_classes=["upload-card"]):
                gr.Markdown("### Signature B")

                image2 = gr.Image(
                    type="filepath",
                    label="Second Signature",
                    height=260
                )

        verify_button = gr.Button(
            "⚡ VERIFY SIGNATURES",
            variant="primary",
            size="lg",
            elem_classes=["verify-btn"]
        )

        gr.Markdown("### 📊 Verification Analysis")

        result = gr.HTML(
            "<div class='warning'>"
            "Upload two signatures to begin verification."
            "</div>"
        )

        with gr.Row():

            distance = gr.Number(
                label="Euclidean Distance",
                precision=4,
                interactive=False
            )

            gr.Number(
                value=THRESHOLD,
                label="Decision Threshold",
                precision=5,
                interactive=False
            )

        gr.Markdown("""
        **Decision rule**

        - Distance ≤ threshold: Predicted genuine match.
        - Distance > threshold: Predicted forged/different.

        This system compares two signatures; it does not independently
        establish a person's identity.
        """)

        verify_button.click(
            fn=verify_signatures,
            inputs=[image1, image2],
            outputs=[result, distance]
        )

        gr.HTML("""
        <div class="footer">
            SignatureAI | Deep Learning Project<br>
            Python • TensorFlow • Keras • Gradio
        </div>
        """)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
