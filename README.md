# UAV-DETR：訓練流程說明
---

## 1️⃣ 環境安裝

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129

2️⃣ 使用 2YOLO.py 轉換資料集

將原始資料轉為 YOLO 格式並放入 dataset_all/train/，同時自動隨機複製一張影像與標註到 val/。

python 2YOLO.py \
  --src_dir  "train" \
  --out_root "dataset_all" \
  --seed 50 \
  --input_format topleft


輸出結構：

dataset_all/
├─ data.yaml
├─ train/
│  ├─ images/*.jpg|png
│  └─ labels/*.txt
└─ val/
   ├─ images/<隨機一張>
   └─ labels/<同名標註或空檔>

3️⃣ 模型訓練（RT-DETR）

主要程式：

from ultralytics import RTDETR

yaml_path = "C:/Users/USER/Desktop/CVPDLHW2/UAV-DETR/dataset_all/data.yaml"

model = RTDETR('ultralytics/cfg/models/uavdetr-r18.yaml')

model.train(
    data=str(yaml_path),
    imgsz=1280,
    epochs=400,
    batch=3,
    pretrained=False,
    project='runs-train',
    name='exp_fp16',
    amp=True,
    val=False,
)

4️⃣ 推論（含 TTA）
python inference_tta.py ^
  --weights "C:\Users\USER\Desktop\CVPDLHW2\UAV-DETR\runs\train\exp_fp1610\weights\epoch200.pt" ^
  --test_dir "C:/Users/USER/Desktop/CVPDLHW2/UAV-DETR/dataset/test" ^
  --out_csv "C:/Users/USER/Desktop/CVPDLHW2/UAV-DETR/res18_200e_all_1280r.csv" ^
  --tta --tta_hflip --tta_vflip ^
  --tta_imgsz 1280,1408,1536 ^
  --batch_size 32

推論參數說明
參數	說明
--weights	模型權重檔路徑
--test_dir	測試影像資料夾
--out_csv	輸出結果 CSV 檔路徑
--tta	啟用 Test-Time Augmentation
--tta_hflip, --tta_vflip	水平／垂直翻轉
--tta_imgsz	多尺度推論（逗號分隔）
--batch_size	批次大小（依顯存調整）

5️⃣ 流程摘要

安裝環境：
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu129

執行 2YOLO.py → 全部資料進 train/，隨機建立 val/

執行 train.py → 訓練 200 epochs

執行 inference_tta.py → 啟用 TTA 推論輸出結果 CSV
