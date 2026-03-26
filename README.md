# Road Detection from RGB Orthophoto (GeoTIFF)

פרויקט לזיהוי כבישים מתמונות אורתופוטו RGB ולהפקת מאסק בינארי גיאוגרפי (GeoTIFF) מיושר לתמונה המקורית.
המערכת מנוהלת דרך אפליקציית `tkinter` פשוטה.

## מבנה תיקיות מומלץ

```text
roads_detection/
  data/
    train/
      images/   # קבצי RGB GeoTIFF
      masks/    # מאסקים בינאריים תואמים (0/1 או 0/255)
  checkpoints/
  outputs/
```

## התקנה

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## הפעלה דרך אפליקציה (מומלץ)

```powershell
python app.py
```

באפליקציה יש 3 טאבים:

- **Train** - אימון המודל
- **Predict** - יצירת מאסק בינארי לתמונה מעוגנת
- **Datasets** - קישורים ל-datasets מומלצים

להכי טוב עם דאטה קטן:

- בחר `Model=deeplabv3_resnet50`
- סמן `Use pretrained backbone`
- השאר `Freeze Backbone Epochs=3`
- אם יש לך משקולות קיימות, מלא `Init Checkpoint (Optional)` כדי להתחיל מהן

## Datasets מומלצים

1. **Massachusetts Roads (מומלץ להתחלה)**
  - מקור: https://www.cs.toronto.edu/~vmnih/data/
  - כולל חלוקה ל-Train/Validation/Test עם input ו-target maps.

2. **SpaceNet Roads (מומלץ לאימון production-grade)**
  - מקור: https://spacenet.ai/spacenet-roads-dataset/
  - 8,000+ km כבישים מתויגים ב-4 אזורים (Vegas, Paris, Shanghai, Khartoum)
  - תמונות לווין 400x400m ברזולוציה גבוהה + GeoJSON של קווי כבישים
  - **הוראות שימוש מפורטות בסעיף "שימוש ב-SpaceNet" למטה**

## שימוש ב-SpaceNet Roads Dataset

SpaceNet מספק תמונות לווין RGB + תיוגי vectors (GeoJSON), אבל לאימון צריך להמיר את ה-GeoJSON למאסק רסטר בינארי.

### שלב 1: הורדת הדאטה

צריך AWS CLI מותקן ([הוראות התקנה](https://aws.amazon.com/cli/)):

```powershell
# Sample (10 tiles לבדיקה):
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz .

# או להוריד AOI מלא, לדוגמה Vegas (25GB):
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_2_Vegas.tar.gz .
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_train_AOI_2_Vegas_geojson_roads_speed.tar.gz .
```

חילוץ:
```powershell
tar -xzf SN3_roads_train_AOI_2_Vegas.tar.gz
tar -xzf SN3_roads_train_AOI_2_Vegas_geojson_roads_speed.tar.gz
```

מבנה אחרי החילוץ:
```
AOI_2_Vegas/
  RGB-PanSharpen/
    RGB-PanSharpen_AOI_2_Vegas_img1.tif
    RGB-PanSharpen_AOI_2_Vegas_img2.tif
    ...
  geojson_roads_speed/
    RGB-PanSharpen_AOI_2_Vegas_img1.geojson
    RGB-PanSharpen_AOI_2_Vegas_img2.geojson
    ...
```

### שלב 2: המרת GeoJSON למאסקים בינאריים

השתמש ב-loader המובנה:

```powershell
.\.venv\Scripts\python.exe -m src.roads.spacenet_loader ^
  data/spacenet/AOI_2_Vegas/RGB-PanSharpen ^
  data/spacenet/AOI_2_Vegas/geojson_roads_speed ^
  data/spacenet/AOI_2_Vegas/masks ^
  2.5
```

הפרמטר האחרון (2.5) זה רוחב הכביש במטרים לצורך buffer סביב הקו המרכזי.  
כברירת מחדל 2.0 מטרים, אבל ניתן להתאים לפי סוג הכביש.

### שלב 3: אימון

אחרי ההמרה, אפשר לאמן:

```powershell
.\.venv\Scripts\python.exe train.py ^
  --images-dir data/spacenet/AOI_2_Vegas/RGB-PanSharpen ^
  --masks-dir data/spacenet/AOI_2_Vegas/masks ^
  --model deeplabv3_resnet50 ^
  --pretrained-backbone ^
  --freeze-backbone-epochs 3 ^
  --epochs 25 ^
  --batch-size 4 ^
  --lr 1e-4 ^
  --output checkpoints/spacenet_vegas.pt
```

או דרך ה-GUI (טאב Train), לחץ על "Browse" ובחר את התיקיות המתאימות.

### הערות SpaceNet

- **8-band images**: אם הורדת תמונות 8-band במקום RGB-PanSharpen, תצטרך לחלץ RGB באמצעות `extract_rgb_from_8band()` ב-[spacenet_loader.py](src/roads/spacenet_loader.py).
- **Road buffer**: כבישים ראשיים רחבים יותר, אפשר להגדיל ל-4–5 מטרים; שבילים צרים 1–2 מטרים.
- **AOIs שונים**: כל AOI (Vegas, Paris, Shanghai, Khartoum) מייצג אזור גיאוגרפי וסגנון כבישים שונה. מומלץ לשלב מספר AOIs לאימון robust יותר.
- **Metric**: SpaceNet משתמש ב-APLS (Average Path Length Similarity) שמודד קישוריות רשת ולא רק דיוק פיקסל. זה מתקדם — בשלב ראשון התמקד בדיוק segmentation.

## CLI (חלופה)

### אימון

```powershell
python train.py --images-dir data/train/images --masks-dir data/train/masks --epochs 30 --batch-size 4 --output checkpoints/road_unet.pt
```

דוגמה מומלצת לדאטה קטן (Transfer Learning):

```powershell
python train.py --images-dir data/train/images --masks-dir data/train/masks --model deeplabv3_resnet50 --pretrained-backbone --freeze-backbone-epochs 3 --epochs 30 --batch-size 4 --lr 1e-4 --output checkpoints/road_deeplab.pt
```

דוגמה למיטוב ממשקולות מוכנות:

```powershell
python train.py --images-dir data/train/images --masks-dir data/train/masks --model deeplabv3_resnet50 --pretrained-backbone --init-checkpoint checkpoints/external_or_old_best.pt --freeze-backbone-epochs 2 --epochs 20 --lr 1e-4 --output checkpoints/road_finetuned.pt
```

הערה: אם המשקולות מארכיטקטורה שונה, טעינה מלאה עלולה להיכשל. כברירת מחדל מתבצעת טעינה חלקית (רק שכבות תואמות), וזה לרוב מה שרוצים ב-fine-tuning.

### חיזוי על תמונה מעוגנת

```powershell
python predict.py --input data/inference/ortho_rgb.tif --checkpoint checkpoints/road_unet.pt --output outputs/road_mask.tif --tile-size 512 --overlap 64 --threshold 0.5
```

אפשר להוסיף `--model auto` (ברירת מחדל) כדי לזהות אוטומטית את הארכיטקטורה מתוך ה-checkpoint.

הפלט `outputs/road_mask.tif` נשמר עם אותו georeference (CRS + transform) של תמונת הקלט.

## הערות חשובות

- תמונות אימון ומאסקים חייבים להיות בעלי אותו שם קובץ (למשל `tile_001.tif` בשתי התיקיות).
- נדרש קלט RGB עם 3 ערוצים.
- מומלץ להתחיל עם 50–200 דוגמאות מסומנות לפחות כדי לקבל תוצאות שימושיות.
- עבור כמות קטנה של תוויות, עדיף Transfer Learning מאשר אימון מאפס.
