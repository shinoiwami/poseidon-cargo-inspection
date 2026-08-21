# Cargo Inspection AI ("Security Screening AI" demo) — portable container image.
# Works unchanged on Google Cloud Run, Azure Container Apps, AWS Fargate/App Runner,
# Hugging Face Docker Spaces, or a plain VPS via `docker run`; only the deployment
# command/config around this image differs per platform.

FROM python:3.12-slim

WORKDIR /app

# システムライブラリ: torchvision/opencv系が画像デコードに必要とするもの
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# torch/torchvisionはCPU専用ビルドを明示的に先にインストールする。
# 何もしないとGPU(CUDA)対応のフルビルドが入り、Cloud Run(GPUなし)では
# 一切使わないCUDA関連ライブラリだけでイメージが数GB膨らむ
# （実測: 10.6GB → CPU専用化後は1〜2GB程度まで縮む見込み）。
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY cargo_inspection/ ./cargo_inspection/
COPY config/ ./config/

# 学習済み重みのみを明示的にコピーする（xray_train_runs/配下には学習曲線・
# train_batch*.jpg等の付随成果物も大量にあるが、CLCXray由来の可視化画像を
# 誤って含めないよう、必要な5ファイルだけを個別に指定する）。
COPY xray_train_runs/final200_yolo26n/weights/epoch35.pt \
     xray_train_runs/final200_yolo26n/weights/epoch35.pt
COPY xray_train_runs/final200_yolo26s/weights/epoch25.pt \
     xray_train_runs/final200_yolo26s/weights/epoch25.pt
COPY xray_train_runs/final200_rfdetr/checkpoint_best_regular.pth \
     xray_train_runs/final200_rfdetr/checkpoint_best_regular.pth
COPY xray_train_runs/final200_faster_rcnn/weights_epoch20.pt \
     xray_train_runs/final200_faster_rcnn/weights_epoch20.pt
COPY xray_train_runs/final200_faster_rcnn/classes.json \
     xray_train_runs/final200_faster_rcnn/classes.json

ENV PORT=8080
EXPOSE 8080

CMD ["python", "app.py"]
