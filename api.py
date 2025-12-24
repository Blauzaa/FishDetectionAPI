import os
import torch
import mmcv
import numpy as np
from flask import Flask, request, jsonify
from mmengine.config import Config
from mmdet.apis import init_detector, inference_detector

import base64
from PIL import Image
import io

CONFIG_FILE = 'mmdetection/configs/swin/retinanet_swin-s-p4-w7_fpn_1x_coco_custom.py'
# CHECKPOINT_FILE = 'best_coco_bbox_mAP_epoch_89.pth' 
CHECKPOINT_FILE = 'best_coco_bbox_mAP_epoch_140.pth' 
# CHECKPOINT_FILE = 'best_coco_bbox_mAP_epoch_186.pth' #model dataset campuran model 11
# CHECKPOINT_FILE = 'best_coco_bbox_mAP_epoch_191.pth' #model dataset pure model 10
CLASSES = (
    'Betta', 'Discuss', 'Glofish', 'Goldfish', 'Guppy', 'Gurami',
    'Manfish', 'Molly', 'Swordtail', 'Tiger Barb'
)
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'


# Inisialisasi Aplikasi Flask & Model AI

app = Flask(__name__)

print(f"--- Memuat model ke device: {DEVICE} ---")
try:
    _orig_torch_load = torch.load
    def torch_load_wrapper(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)
    torch.load = torch_load_wrapper
    # Ini memuat seluruh konfigurasi, termasuk definisi test_pipeline dari file config
    cfg = Config.fromfile(CONFIG_FILE)
    
    if hasattr(cfg.model, 'bbox_head'):
        cfg.model.bbox_head.num_classes = len(CLASSES)
    elif hasattr(cfg.model, 'roi_head'):
        cfg.model.roi_head.bbox_head.num_classes = len(CLASSES)
    print(f"--- Jumlah kelas di model diatur ke: {len(CLASSES)} ---")
    # Ini menginisialisasi model berdasarkan konfigurasi tersebut
    model = init_detector(cfg, CHECKPOINT_FILE, device=DEVICE)
    print("--- Model berhasil dimuat. Server siap menerima request. ---")
    
except Exception as e:
    print(f"FATAL: Gagal memuat model. Error: {e}")
    model = None


# Endpoint API untuk Prediksi
@app.route('/predict', methods=['POST'])
def predict():
    
    if model is None:
        return jsonify({'error': 'Model tidak berhasil dimuat, periksa log server.'}), 500
    if 'image' not in request.json:
        return jsonify({'error': 'Request harus menyertakan field "image" (base64 string).'}), 400

    print("\n--- Menerima request dan mulai memproses... ---")

    # --- 1. Menerima dan Memproses Input dari Flutter ---
    data = request.json
    try:
        image_data = base64.b64decode(data['image'])
        image = Image.open(io.BytesIO(image_data))
        img_np = np.array(image.convert('RGB'))
        # Dapatkan ukuran asli gambar untuk penskalaan di Flutter
        original_width, original_height = image.size
    except Exception as e:
        return jsonify({'error': f'Gagal memproses gambar base64: {e}'}), 400

    score_thr = float(data.get('confidence_threshold', 0.3))
    print(f"--- Gambar berhasil di-decode. Ukuran threshold: {score_thr} ---")

    # --- 2. Menjalankan Inference Model AI ---
    try:
        print("--- Mulai inference... Ini mungkin butuh waktu lama. ---")
        result = inference_detector(model, img_np)
        print("--- Inference SELESAI. Memfilter hasil... ---")
        result.pred_instances = result.pred_instances[result.pred_instances.scores > score_thr]
        print("--- Hasil berhasil difilter. ---")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("--- Cache VRAM CUDA telah dibersihkan. ---")
        
    except Exception as e:
        print(f"!!!!! TERJADI ERROR SAAT INFERENCE: {e} !!!!!")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return jsonify({'error': f'Terjadi error saat inference: {e}'}), 500

    # --- 3. Membuat Rekapitulasi DAN DAFTAR KOORDINAT ---
    print("--- Membuat rekapitulasi dan data kotak... ---")
    pred_instances = result.pred_instances
    
    boxes_tensor = pred_instances.bboxes.cpu().numpy()
    scores_tensor = pred_instances.scores.cpu().numpy()
    labels_tensor = pred_instances.labels.cpu().numpy()

    boxes_data = []
    for i in range(len(boxes_tensor)):
        box = boxes_tensor[i]
        label_index = int(labels_tensor[i])
        boxes_data.append({
            'box': [float(coord) for coord in box], # [x1, y1, x2, y2]
            'label': CLASSES[label_index],
            'score': float(scores_tensor[i])
        })

    recapitulation = {name: int((labels_tensor == i).sum()) for i, name in enumerate(CLASSES)}
    recapitulation_filtered = {k: v for k, v in recapitulation.items() if v > 0}
    total_detected = int(len(labels_tensor))

    # --- 4. Mengirim Response KECIL Kembali ke Flutter ---
    print("--- Proses selesai. Mengirim response KOORDINAT (kecil). ---")
    return jsonify({
        'original_image_size': {'width': original_width, 'height': original_height}, # Kirim ukuran asli
        'boxes': boxes_data,
        'recapitulation': recapitulation_filtered,
        'total_detected': total_detected
    })


# Menjalankan Server Flask

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True, use_reloader=False)