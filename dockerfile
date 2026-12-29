FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Download the VGG16 ImageNet weights once, while building
ENV KERAS_HOME=/app/.keras
RUN python -c "from tensorflow.keras.applications import VGG16; VGG16(weights='imagenet', include_top=False, input_shape=(200, 200, 3))" \
    && chmod -R 777 /app/.keras

COPY app.py helmnet_head.npz ./

EXPOSE 8501

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
