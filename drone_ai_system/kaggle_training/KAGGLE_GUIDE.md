# Kaggle Training Guide
# Train YOLOv8s on VisDrone — Free GPU (T4/P100)

---

## Why Kaggle?

| | Your PC (RTX 3050) | Kaggle T4 |
|--|-------------------|-----------|
| VRAM | 4 GB | 16 GB |
| Batch size | 4 | 16 |
| Training time (100 epochs) | ~6-8 hours | ~2-3 hours |
| Cost | electricity | FREE |

---

## Step 1 — Upload the VisDrone Dataset to Kaggle

1. Go to https://www.kaggle.com/datasets
2. Click **New Dataset**
3. Upload your VisDrone folder with this structure:
   ```
   VisDrone2019-DET-train/
       images/   (6471 .jpg files)
       labels/   (6471 .txt files)
   VisDrone2019-DET-val/
       images/   (548 .jpg files)
       labels/   (548 .txt files)
   ```
4. Name it `visdrone2019`
5. Click **Create**

> If the dataset is too large to upload, search Kaggle for existing
> VisDrone datasets — several are already uploaded publicly.

---

## Step 2 — Create a New Notebook

1. Go to https://www.kaggle.com/code
2. Click **New Notebook**
3. Click **File → Import Notebook**
4. Upload `kaggle_train.ipynb` from this folder

---

## Step 3 — Add the Dataset

1. In your notebook, click **+ Add Data** (right panel)
2. Search for `visdrone2019` (your dataset or a public one)
3. Click **Add**
4. It will appear at `/kaggle/input/visdrone2019/`

---

## Step 4 — Enable GPU

1. In the notebook, click **Settings** (right panel)
2. Under **Accelerator**, select **GPU T4 x2** or **GPU P100**
3. Click **Save**

---

## Step 5 — Update the Dataset Path

In Cell 3 of the notebook, update this line:
```python
DATASET_PATH = '/kaggle/input/visdrone2019'   # <-- UPDATE THIS
```

Change `visdrone2019` to match your actual dataset name.
Check the exact path by running:
```python
import os
for f in os.listdir('/kaggle/input'):
    print(f)
```

---

## Step 6 — Run All Cells

Click **Run All** or run cells one by one.

Expected output:
```
GPU: Tesla T4
VRAM: 15.8 GB
CUDA: 12.x

Phase 1 (20 epochs): ~15 minutes
Phase 2 (100 epochs): ~2-3 hours

=== FINAL METRICS ===
mAP50:     0.55-0.62
mAP50-95:  0.32-0.38
Precision: 0.65-0.72
Recall:    0.55-0.62
```

---

## Step 7 — Download best.pt

1. After training completes, go to the **Output** tab (right panel)
2. Find `visdrone_best.pt`
3. Click the download icon
4. Save it somewhere on your PC

---

## Step 8 — Integrate into the Drone System

1. Copy `visdrone_best.pt` to your project folder:
   ```
   C:\Users\A\Desktop\object dectation model\visdrone_best.pt
   ```

2. Open `drone_ai_system/config/settings.py` and update:
   ```python
   YOLO_MODEL = r"visdrone_best.pt"
   ```

3. Run the system:
   ```
   .\venv\Scripts\python.exe drone_ai_system\main.py
   ```

That's it. The system will automatically load your trained model.

---

## Expected Performance After Full Training

| Metric | Before (10 epochs) | After (120 epochs Kaggle) |
|--------|-------------------|--------------------------|
| mAP50 | 0.308 | 0.55 - 0.62 |
| mAP50-95 | 0.176 | 0.32 - 0.38 |
| Precision | 0.409 | 0.65 - 0.72 |
| Recall | 0.310 | 0.55 - 0.62 |

---

## Troubleshooting

**"No images found"**
- Check DATASET_PATH matches your actual Kaggle dataset path
- Run `os.listdir('/kaggle/input')` to see what's available

**"CUDA out of memory"**
- Reduce batch size: change `batch = 16` to `batch = 8`

**Training stops early (patience=30)**
- Normal — model converged. The best.pt is still saved.

**Notebook times out (Kaggle 12h limit)**
- Phase 1 + Phase 2 together take ~3 hours on T4
- If it times out, download the last checkpoint and resume

**Resume from checkpoint**
```python
model = YOLO('/kaggle/working/runs/phase2_fulltune/weights/last.pt')
model.train(resume=True)
```

---

## After You Download best.pt

Send me the file (or tell me the path) and I will:
1. Update `settings.py` to point to it
2. Update `target_classes.py` if class IDs changed
3. Verify it loads correctly
4. Run a quick detection test
