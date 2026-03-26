# מדריך מהיר: אימון על SpaceNet וחיזוי על תמונה חדשה

## תרחיש שימוש
אתה רוצה **לאמן מודל על dataset גדול (SpaceNet)** ואז **להשתמש בו כדי לזהות כבישים בתמונה משלך** (אורתופוטו מקומי, תמונת רחפן, וכו').

---

## שלב 1: הכנת דאטה מ-SpaceNet

### 1.1 הורדה מ-AWS

צריך חשבון AWS + AWS CLI מותקן.

```powershell
# הורדת Sample (10 תמונות לבדיקה ראשונית - 728 MB)
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz .

# או לדוגמה המלאה של Vegas (25GB) אם יש מקום ולוקח זמן:
# aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_2_Vegas.tar.gz .
# aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_2_Vegas_geojson_roads_speed.tar.gz .
```

### 1.2 חילוץ הקבצים

```powershell
# צור תיקייה לדאטה
mkdir data\spacenet

# חלץ (tar זמין ב-Windows 10+ או דרך Git Bash / 7-Zip)
tar -xzf SN3_roads_sample.tar.gz -C data\spacenet

# תקבל מבנה כזה:
# data/spacenet/AOI_2_Vegas/RGB-PanSharpen/*.tif
# data/spacenet/AOI_2_Vegas/geojson_roads/*.geojson
```

### 1.3 המרת GeoJSON למאסקים בינאריים

SpaceNet מגיע עם וקטורים (GeoJSON), אבל אנחנו צריכים מאסקי רסטר לאימון.

```powershell
# הפעלת הסקריפט שהכנתי
.\.venv\Scripts\python.exe -m src.roads.spacenet_loader data\spacenet\AOI_2_Vegas\RGB-PanSharpen data\spacenet\AOI_2_Vegas\geojson_roads data\spacenet\AOI_2_Vegas\masks 2.5
```

**מה זה עושה?**
- קורא את התמונות מ-`RGB-PanSharpen/`
- קורא את קווי הכבישים מ-`geojson_roads/`
- יוצר מאסקים בינאריים ב-`masks/` (0=רקע, 255=כביש)
- הפרמטר `2.5` זה רוחב buffer במטרים סביב קו הכביש (adjust לפי צורך)

אחרי זה תהיה לך:
```
data/spacenet/AOI_2_Vegas/
  RGB-PanSharpen/       ← תמונות RGB
  masks/                ← מאסקים בינאריים (נוצר עכשיו)
```

---

## שלב 2: אימון המודל

### דרך 1: GUI (קל יותר)

```powershell
.\.venv\Scripts\python.exe app.py
```

בטאב **Train**:
- **Images Directory**: לחץ Browse → בחר `data\spacenet\AOI_2_Vegas\RGB-PanSharpen`
- **Masks Directory**: לחץ Browse → בחר `data\spacenet\AOI_2_Vegas\masks`
- **Model**: בחר `deeplabv3_resnet50`
- סמן ✅ **Use pretrained backbone**
- **Freeze Backbone Epochs**: 3
- **Epochs**: 20-30
- **Batch Size**: 4 (או 2 אם יש בעיות RAM/GPU)
- **Learning Rate**: 0.0001
- **Output Checkpoint**: `checkpoints\spacenet_model.pt`
- לחץ **Start Training**

### דרך 2: CLI (מהיר ומדויק)

```powershell
.\.venv\Scripts\python.exe train.py --images-dir data\spacenet\AOI_2_Vegas\RGB-PanSharpen --masks-dir data\spacenet\AOI_2_Vegas\masks --model deeplabv3_resnet50 --pretrained-backbone --freeze-backbone-epochs 3 --epochs 25 --batch-size 4 --lr 0.0001 --output checkpoints\spacenet_model.pt
```

**תוצאה**: המודל המאומן יישמר ב-`checkpoints\spacenet_model.pt`

---

## שלב 3: חיזוי על תמונה חדשה שלך

עכשיו אתה יכול לקחת **כל תמונה RGB** (לא חייבת להיות מ-SpaceNet) ולהריץ עליה את המודל.

### דרישות לתמונת הקלט

✅ תמונה RGB (3 ערוצים)  
✅ פורמט: GeoTIFF (`.tif`) **מומלץ** למיקום גיאוגרפי, או PNG/JPG רגיל  
✅ גודל: כל גודל (הסקריפט מחלק לחלונות אוטומטית)

### דרך 1: GUI

```powershell
.\.venv\Scripts\python.exe app.py
```

בטאב **Predict**:
- **Input Image**: לחץ Browse → בחר את התמונה שלך (למשל `my_aerial_photo.tif`)
- **Model Checkpoint**: לחץ Browse → בחר `checkpoints\spacenet_model.pt`
- **Output Mask Path**: שם הקובץ לשמירה (למשל `outputs\my_roads_mask.tif`)
- **Tile Size**: 512 (ברירת מחדל)
- **Overlap**: 64 (ברירת מחדל)
- **Threshold**: 0.5 (אם יש יותר מדי False Positives, הגדל ל-0.6 או 0.7)
- לחץ **Run Prediction**

### דרך 2: CLI

```powershell
.\.venv\Scripts\python.exe predict.py --input path\to\my_image.tif --checkpoint checkpoints\spacenet_model.pt --output outputs\my_roads_mask.tif --tile-size 512 --overlap 64 --threshold 0.5
```

**תוצאה**: תקבל מאסק בינארי `outputs\my_roads_mask.tif` עם:
- 0 = רקע (לא כביש)
- 1 = כביש

אם התמונה המקורית הייתה GeoTIFF עם georeference, המאסק יהיה מעוגן באותה מערכת קואורדינטות.

---

## דוגמה מלאה (Copy-Paste)

```powershell
# 1. הורדה וחילוץ
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz .
tar -xzf SN3_roads_sample.tar.gz -C data\spacenet

# 2. המרת GeoJSON למאסקים
.\.venv\Scripts\python.exe -m src.roads.spacenet_loader data\spacenet\AOI_2_Vegas\RGB-PanSharpen data\spacenet\AOI_2_Vegas\geojson_roads data\spacenet\AOI_2_Vegas\masks 2.5

# 3. אימון
.\.venv\Scripts\python.exe train.py --images-dir data\spacenet\AOI_2_Vegas\RGB-PanSharpen --masks-dir data\spacenet\AOI_2_Vegas\masks --model deeplabv3_resnet50 --pretrained-backbone --freeze-backbone-epochs 3 --epochs 25 --batch-size 4 --lr 0.0001 --output checkpoints\spacenet_model.pt

# 4. חיזוי על תמונה משלך
.\.venv\Scripts\python.exe predict.py --input my_drone_photo.tif --checkpoint checkpoints\spacenet_model.pt --output outputs\roads_detected.tif
```

---

## טיפים

### תמונת קלט לא GeoTIFF?
אם יש לך PNG/JPG רגיל, אפשר להמיר ל-GeoTIFF עם GDAL:
```powershell
gdal_translate -of GTiff input.jpg output.tif
```

או פשוט לבדוק אם predict.py תומך ב-PNG ישירות (אם לא, פשוט להוסיף PIL.Image loading).

### מאסק המוצא לא טוב?
- **יותר מדי false positives** (מזהה כבישים במקומות שאין): העלה `--threshold` ל-0.6 או 0.7
- **מפספס כבישים** (יותר מדי false negatives): הורד `--threshold` ל-0.4 או 0.3
- **צריך יותר אימון**: הגדל `--epochs` או צרף יותר AOIs מ-SpaceNet

### שילוב מספר AOIs
לאימון robust יותר, שלב מספר אזורים:
```powershell
# הורד Paris + Shanghai + Vegas
# המר את כולם למאסקים
# העתק הכל לתיקייה משותפת:
data\spacenet\combined\images\
data\spacenet\combined\masks\
```

---

## סיכום
1. **אימון**: SpaceNet → המר GeoJSON למאסקים → אמן מודל → שמור checkpoint
2. **חיזוי**: תמונה חדשה → טען checkpoint → הרץ predict → קבל מאסק בינארי
3. **התמונה החדשה לא חייבת להיות מאותו מקור או AOI** — המודל לומד "איך נראים כבישים" באופן כללי.

זהו! 🚀
