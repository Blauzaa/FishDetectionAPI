import os
import requests
import base64
import json
import shutil
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

# ==================================================================
# KONFIGURASI - SILAKAN UBAH BAGIAN INI SESUAI KEBUTUHAN
# ==================================================================
API_URL = "http://192.168.18.118:8080/predict" 
DATA_UJI_ROOT = "datauji" 
HASIL_ROOT = "hasil_pengujian_datasetcampuran_0.6"
CONFIDENCE_THRESHOLD = 0.6
# ==================================================================
# DATA SEBENARNYA (GROUND TRUTH)
# ==================================================================
GROUND_TRUTH = {
    "1.1": {'Goldfish': 1}, "1.2": {'Manfish': 3}, "1.3": {'Swordtail': 10},
    "1.4": {'Goldfish': 1, 'Manfish': 1, 'Tiger Barb': 1},
    "1.5": {'Gurami': 3, 'Tiger Barb': 3, 'Guppy': 3},
    "1.6": {'Molly': 10, 'Swordtail': 10, 'Glofish': 10},
    "1.7": {'Glofish': 1, 'Gurami': 1, 'Betta': 1, 'Goldfish': 1, 'Discuss': 1, 'Manfish': 1},
    "1.8": {'Manfish': 3, 'Tiger Barb': 3, 'Molly': 3, 'Swordtail': 3, 'Glofish': 3, 'Gurami': 3},
    "1.9": {'Tiger Barb': 5, 'Guppy': 5, 'Molly': 5, 'Glofish': 5, 'Swordtail': 5, 'Gurami': 5},
    "1.10": {
        'Betta': 1, 'Discuss': 1, 'Glofish': 1, 'Goldfish': 1, 'Guppy': 1, 
        'Gurami': 1, 'Manfish': 1, 'Molly': 1, 'Swordtail': 1, 'Tiger Barb': 1
    },
    "2.1": {'Goldfish': 1}, "2.2": {'Manfish': 3}, "2.3": {'Swordtail': 10},
    "2.4": {'Goldfish': 1, 'Manfish': 1, 'Tiger Barb': 1},
    "2.5": {'Gurami': 3, 'Tiger Barb': 3, 'Guppy': 3},
    "2.6": {'Molly': 10, 'Swordtail': 10, 'Glofish': 10},
    "2.7": {'Glofish': 1, 'Gurami': 1, 'Betta': 1, 'Goldfish': 1, 'Discuss': 1, 'Manfish': 1},
    "2.8": {'Manfish': 3, 'Tiger Barb': 3, 'Molly': 3, 'Swordtail': 3, 'Glofish': 3, 'Gurami': 3},
    "2.9": {'Tiger Barb': 5, 'Guppy': 5, 'Molly': 5, 'Glofish': 5, 'Swordtail': 5, 'Gurami': 5},
    "2.10": {
        'Betta': 1, 'Discuss': 1, 'Glofish': 1, 'Goldfish': 1, 'Guppy': 1, 
        'Gurami': 1, 'Manfish': 1, 'Molly': 1, 'Swordtail': 1, 'Tiger Barb': 1
    }, 
    "3.1": {'Goldfish': 1}, "3.2": {'Manfish': 1, 'Goldfish': 1, 'Tiger barb': 1}, "3.3": {'Manfish': 1, 'Goldfish': 1, 'Tiger barb': 1, 'Glofish': 1, 'Molly': 1},
    "3.4": {'Goldfish': 1, 'Manfish': 1, 'Tiger Barb': 1},
    "3.5": {'Gurami': 3, 'Tiger Barb': 3, 'Guppy': 3},
    "3.6": {'Molly': 10, 'Swordtail': 10, 'Glofish': 10},
    "3.7": {'Glofish': 1, 'Gurami': 1, 'Betta': 1, 'Goldfish': 1, 'Discuss': 1, 'Manfish': 1},
    "3.8": {'Manfish': 3, 'Tiger Barb': 3, 'Molly': 3, 'Swordtail': 3, 'Glofish': 3, 'Gurami': 3},
    "3.9": {'Tiger Barb': 5, 'Guppy': 5, 'Molly': 5, 'Glofish': 5, 'Swordtail': 5, 'Gurami': 5},
    "3.10": {
        'Betta': 1, 'Discuss': 1, 'Glofish': 1, 'Goldfish': 1, 'Guppy': 1, 
        'Gurami': 1, 'Manfish': 1, 'Molly': 1, 'Swordtail': 1, 'Tiger Barb': 1
    }
}

# ==================================================================
# FUNGSI BANTU BARU UNTUK METRIK LANJUTAN
# ==================================================================

def generate_metrics_report(true_recap, detected_recap):
    """
    Menghitung precision, recall per kelas, macro-average, dan global accuracy
    sesuai dengan definisi EvidentlyAI (multi-class metrics).
    """
    per_class_stats = {}
    all_classes = sorted(list(set(true_recap.keys()) | set(detected_recap.keys())))

    total_tp = 0
    total_samples = sum(true_recap.values())  # total ikan sebenarnya

    # 1. Hitung TP, FP, FN, Precision, Recall per kelas
    for fish_class in all_classes:
        true_count = true_recap.get(fish_class, 0)
        detected_count = detected_recap.get(fish_class, 0)

        tp = min(true_count, detected_count)
        fp = max(0, detected_count - true_count)
        fn = max(0, true_count - detected_count)

        total_tp += tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        per_class_stats[fish_class] = {
            'TP': tp, 'FP': fp, 'FN': fn,
            'Precision': precision, 'Recall': recall
        }

    # 2. Hitung macro-average (rata-rata dari semua kelas)
    num_classes = len(all_classes)
    if num_classes > 0:
        macro_precision = sum(s['Precision'] for s in per_class_stats.values()) / num_classes
        macro_recall = sum(s['Recall'] for s in per_class_stats.values()) / num_classes
    else:
        macro_precision = 1.0
        macro_recall = 1.0

    # 3. Hitung global accuracy sesuai EvidentlyAI
    #    Accuracy = jumlah prediksi benar / total sampel
    global_accuracy = total_tp / total_samples if total_samples > 0 else 1.0

    # 4. Format laporan teks
    report_lines = []
    report_lines.append("--- METRIK GLOBAL ---")
    report_lines.append(f"Accuracy (Global) : {global_accuracy:.2%}\n")

    report_lines.append("--- METRIK MAKRO (RATA-RATA SEMUA KELAS) ---")
    report_lines.append(f"Macro Precision   : {macro_precision:.2%}")
    report_lines.append(f"Macro Recall      : {macro_recall:.2%}\n")

    report_lines.append("--- METRIK PER KELAS ---")
    if not all_classes:
        report_lines.append("(Tidak ada kelas untuk dievaluasi)")
    else:
        for fish_class, stats in per_class_stats.items():
            report_lines.append(f"Kelas: {fish_class}")
            report_lines.append(f"  - Precision: {stats['Precision']:<8.2%} (TP:{stats['TP']}, FP:{stats['FP']})")
            report_lines.append(f"  - Recall   : {stats['Recall']:<8.2%} (TP:{stats['TP']}, FN:{stats['FN']})")

    return "\n".join(report_lines)

# ==================================================================
# FUNGSI BANTU LAINNYA
# ==================================================================

def draw_boxes_on_image(image_path, boxes_data, output_path):
    """Menggambar bounding box tebal dan teks besar."""
    try:
        with Image.open(image_path).convert("RGB") as img:
            draw = ImageDraw.Draw(img)
            font_size = 70
            try: font = ImageFont.truetype("arial.ttf", font_size)
            except IOError: font = ImageFont.load_default()

            color = "lime"
            for item in boxes_data:
                box, label, score = item['box'], item['label'], item['score']
                draw.rectangle(box, outline=color, width=5)
                text = f"{label} {score:.0%}"
                text_bbox = draw.textbbox((0, 0), text, font=font)
                text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
                padding = 7
                label_bg_coords = [box[0], box[1], box[0] + text_width + padding, box[1] + text_height + padding]
                draw.rectangle(label_bg_coords, fill=color)
                draw.text((box[0] + (padding/2), box[1] + (padding/2)), text, fill="black", font=font)
            img.save(output_path, "JPEG", quality=95)
    except Exception as e:
        print(f"  [ERROR VISUALISASI] Gagal menggambar pada gambar {os.path.basename(image_path)}: {e}")

def format_recap_for_file(header, recap_dict):
    lines = [f"--- {header} ---"]
    if not recap_dict: lines.append(" (Tidak ada data)")
    else:
        for fish_type, count in sorted(recap_dict.items()): lines.append(f"- {fish_type}: {count}")
    total = sum(recap_dict.values())
    lines.append(f"TOTAL: {total}\n")
    return "\n".join(lines)

# ==================================================================
# FUNGSI UTAMA
# ==================================================================
def run_test():
    print(f"Memulai pengujian otomatis dari folder: '{DATA_UJI_ROOT}'")
    os.makedirs(HASIL_ROOT, exist_ok=True)
    for root, dirs, files in os.walk(DATA_UJI_ROOT):
        if root == DATA_UJI_ROOT: continue
        relative_path = os.path.relpath(root, DATA_UJI_ROOT)
        output_dir = os.path.join(HASIL_ROOT, relative_path)
        os.makedirs(output_dir, exist_ok=True)
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files: continue
        print(f"\n[MEMPROSES FOLDER]: {relative_path}")
        try:
            scenario_key = os.path.basename(root).split(' ')[1]
            true_recap = GROUND_TRUTH.get(scenario_key, {})
        except IndexError:
            scenario_key, true_recap = None, {}
            print(f"  [PERINGATAN] Tidak bisa mendapatkan kunci skenario dari nama folder '{os.path.basename(root)}'.")

        for i, filename in enumerate(tqdm(image_files, desc="  Menguji Gambar"), 1):
            input_image_path = os.path.join(root, filename)
            try:
                with open(input_image_path, "rb") as image_file:
                    encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
            except IOError:
                tqdm.write(f"  [ERROR] Gagal membaca file: {filename} - {e}")
                continue
            payload = {'image': encoded_string, 'confidence_threshold': CONFIDENCE_THRESHOLD}
            try:
                response = requests.post(API_URL, json=payload, timeout=90)
                response.raise_for_status()
                api_result = response.json()
                detected_recap = api_result.get('recapitulation', {})
                boxes_data = api_result.get('boxes', [])
            except requests.exceptions.RequestException as e:
                tqdm.write(f"\n  [ERROR API] Gagal menghubungi API untuk gambar {filename}. Error: {e}")
                continue

            output_original_name = f"original_{i}.jpg"
            output_detected_name = f"detected_{i}.jpg"
            output_txt_name = f"rekapitulasi_{i}.txt"
            output_original_path = os.path.join(output_dir, output_original_name)
            output_detected_path = os.path.join(output_dir, output_detected_name)
            output_txt_path = os.path.join(output_dir, output_txt_name)

            shutil.copy(input_image_path, output_original_path)
            draw_boxes_on_image(input_image_path, boxes_data, output_detected_path)
            
            # --- BAGIAN METRIK SEKARANG MEMANGGIL FUNGSI BARU ---
            metrics_report_str = generate_metrics_report(true_recap, detected_recap)

            file_content = [
                f"File Asli: {filename}", f"Skenario: {relative_path}\n",
                format_recap_for_file("DATA SEBENARNYA (GROUND TRUTH)", true_recap),
                format_recap_for_file("HASIL DETEKSI API", detected_recap),
                metrics_report_str  # Langsung masukkan laporan yang sudah diformat
            ]
            with open(output_txt_path, 'w') as f: f.write("\n".join(file_content))

    print("\n" + "="*50)
    print("PENGUJIAN SELESAI!")
    print(f"Semua hasil telah disimpan di dalam folder '{HASIL_ROOT}'.")
    print("="*50)

if __name__ == '__main__':
    run_test()