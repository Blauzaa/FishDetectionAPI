import os
import requests
import base64
import json
import shutil
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# ==================================================================
# KONFIGURASI 
# ==================================================================
# Ganti path di bawah ini sesuai lokasi folder dataset "Blur 25%" Anda
DATA_UJI_ROOT = 'Uji Ikan Aug Blur(25%)' 

API_URL = "http://192.168.18.118:8080/predict" 
HASIL_ROOT = "hasil_pengujian_blur_25 model 10" # Nama folder output baru
CONFIDENCE_THRESHOLD = 0.8

# ==================================================================
# FUNGSI METRIK (SAMA SEPERTI SEBELUMNYA)
# ==================================================================
def generate_metrics_report(true_recap, detected_recap):
    per_class_stats = {}
    all_classes = sorted(list(set(true_recap.keys()) | set(detected_recap.keys())))

    total_tp = 0
    total_samples = sum(true_recap.values()) 

    for fish_class in all_classes:
        true_count = true_recap.get(fish_class, 0)
        detected_count = detected_recap.get(fish_class, 0)

        tp = min(true_count, detected_count)
        fp = max(0, detected_count - true_count)
        fn = max(0, true_count - detected_count)

        total_tp += tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        per_class_stats[fish_class] = {'TP': tp, 'FP': fp, 'FN': fn, 'Precision': precision, 'Recall': recall}

    num_classes = len(all_classes)
    if num_classes > 0:
        macro_precision = sum(s['Precision'] for s in per_class_stats.values()) / num_classes
        macro_recall = sum(s['Recall'] for s in per_class_stats.values()) / num_classes
    else:
        macro_precision, macro_recall = 1.0, 1.0

    global_accuracy = total_tp / total_samples if total_samples > 0 else 1.0 if total_samples == 0 and not detected_recap else 0.0

    report_lines = []
    report_lines.append("--- METRIK PER GAMBAR ---")
    report_lines.append(f"Accuracy          : {global_accuracy:.2%}")
    report_lines.append(f"Macro Precision   : {macro_precision:.2%}")
    report_lines.append(f"Macro Recall      : {macro_recall:.2%}\n")
    report_lines.append("--- DETAIL PER KELAS ---")
    
    if not all_classes:
        report_lines.append("(Tidak ada deteksi maupun ground truth)")
    else:
        for fish_class, stats in per_class_stats.items():
            report_lines.append(f"Kelas: {fish_class}")
            report_lines.append(f"  - Precision: {stats['Precision']:<8.2%} (TP:{stats['TP']}, FP:{stats['FP']})")
            report_lines.append(f"  - Recall   : {stats['Recall']:<8.2%} (TP:{stats['TP']}, FN:{stats['FN']})")

    return "\n".join(report_lines)

def draw_boxes_on_image(image_path, boxes_data, output_path):
    try:
        with Image.open(image_path).convert("RGB") as img:
            draw = ImageDraw.Draw(img)
            # Font size disesuaikan agar terlihat jelas
            font_size = 40 
            try: font = ImageFont.truetype("arial.ttf", font_size)
            except IOError: font = ImageFont.load_default()

            color = "lime"
            for item in boxes_data:
                box, label, score = item['box'], item['label'], item['score']
                draw.rectangle(box, outline=color, width=4)
                text = f"{label} {score:.0%}"
                text_bbox = draw.textbbox((0, 0), text, font=font)
                text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
                draw.rectangle([box[0], box[1], box[0] + text_width + 10, box[1] + text_height + 10], fill=color)
                draw.text((box[0] + 5, box[1] + 5), text, fill="black", font=font)
            img.save(output_path, "JPEG", quality=95)
    except Exception as e:
        print(f"  [Warning] Gagal visualisasi: {e}")

def format_recap_for_file(header, recap_dict):
    lines = [f"--- {header} ---"]
    if not recap_dict: lines.append(" (Tidak ada data)")
    else:
        for fish_type, count in sorted(recap_dict.items()): lines.append(f"- {fish_type}: {count}")
    return "\n".join(lines)

# ==================================================================
# LOGIKA UTAMA BARU
# ==================================================================
def run_test():
    print(f"Memulai pengujian dataset: '{DATA_UJI_ROOT}'")
    os.makedirs(HASIL_ROOT, exist_ok=True)

    # Loop folder
    for root, dirs, files in os.walk(DATA_UJI_ROOT):
        # Lewati jika kita berada di root folder (karena file gambar ada di dalam subfolder nama ikan)
        if root == DATA_UJI_ROOT:
            continue

        # Ambil nama folder saat ini sebagai NAMA KELAS IKAN (Ground Truth)
        current_folder_name = os.path.basename(root)
        
        # Buat struktur output yang sama
        relative_path = os.path.relpath(root, DATA_UJI_ROOT)
        output_dir = os.path.join(HASIL_ROOT, relative_path)
        os.makedirs(output_dir, exist_ok=True)

        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        if not image_files: continue

        print(f"\n[FOLDER]: {current_folder_name} (Total: {len(image_files)} gambar)")

        for i, filename in enumerate(tqdm(image_files, desc=f"  Proses {current_folder_name}"), 1):
            input_image_path = os.path.join(root, filename)
            
            # --- MENENTUKAN GROUND TRUTH SECARA DINAMIS ---
            # Asumsi: Karena gambar ada di folder 'Betta', maka isinya pasti 1 ekor Betta.
            # Kita gunakan nama folder sebagai kuncinya.
            true_recap = { current_folder_name: 1 }
            
            # --- PROSES API ---
            try:
                with open(input_image_path, "rb") as image_file:
                    encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
                
                payload = {'image': encoded_string, 'confidence_threshold': CONFIDENCE_THRESHOLD}
                response = requests.post(API_URL, json=payload, timeout=60)
                response.raise_for_status()
                api_result = response.json()
                
                detected_recap = api_result.get('recapitulation', {})
                boxes_data = api_result.get('boxes', [])

            except Exception as e:
                tqdm.write(f"  [ERROR] {filename}: {e}")
                continue

            # --- SIMPAN HASIL ---
            output_detected_name = f"detected_{filename}" # Nama file output
            output_txt_name = f"hasil_{os.path.splitext(filename)[0]}.txt"

            output_detected_path = os.path.join(output_dir, output_detected_name)
            output_txt_path = os.path.join(output_dir, output_txt_name)

            # Gambar bounding box
            draw_boxes_on_image(input_image_path, boxes_data, output_detected_path)
            
            # Hitung Metrik
            metrics_report_str = generate_metrics_report(true_recap, detected_recap)

            # Tulis Laporan Text
            file_content = [
                f"File: {filename}",
                f"Folder Asal (Ground Truth): {current_folder_name}\n",
                format_recap_for_file("DATA SEBENARNYA (Dari Nama Folder)", true_recap),
                format_recap_for_file("HASIL DETEKSI API", detected_recap),
                "\n" + metrics_report_str
            ]
            
            with open(output_txt_path, 'w') as f: 
                f.write("\n".join(file_content))

    print("\n" + "="*50)
    print(f"SELESAI! Cek folder '{HASIL_ROOT}' untuk hasilnya.")
    print("="*50)

if __name__ == '__main__':
    run_test()