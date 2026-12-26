# Dongba-OCR

مشروع بحثي للتعرّف الضوئي على رموز الدونغبا في صور المخطوطات. يحدد نموذج YOLO مواضع الرموز، ثم يرتّبها محرك Python حسب ترتيب القراءة، ويحلّل أشكالها باستخدام OpenCV وقاموس مدمج. يعيد المحرك قراءة تقديرية تتضمن الرموز والنطق والمعاني، ويمكنه توليد مسارات SVG للرموز المعزولة.

## ملفات المشروع

| الملف | المحتوى |
| --- | --- |
| [مجموعة بيانات YOLO](01_YOLO_200_Dataset/) | 200 صورة مخطوطة مع تسميات لمواضع الرموز وملف [إعداد البيانات](01_YOLO_200_Dataset/data.yaml). |
| [التقرير البحثي](02_Research_Report_and_Presentation/Dongba_OCR_Research_Report.md) | المنهجية، مراحل المعالجة، والنتائج التجريبية. |
| [العرض التقديمي](02_Research_Report_and_Presentation/Dongba_OCR_Presentation.html) | ملف HTML يمكن تنزيله وفتحه في المتصفح. |
| [تطبيق Android بصيغة APK](DongbaOCR_v1.0.apk) | الإصدار `1.0`. افتح صفحة الملف في GitHub لتنزيله، ثم افتح الملف على جهاز Android. |

## إعداد بيئة Python

نفّذ الأوامر من الطرفية. المثال يستخدم PowerShell على Windows.

```powershell
git clone https://github.com/osalokab/Dongba-OCR.git
cd Dongba-OCR
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ultralytics opencv-python numpy
```

على Linux أو macOS، فعّل البيئة بالأمر `source .venv/bin/activate`.

## تدريب كاشف الرموز على البيانات المرفقة

اضبط قيمة `path` في `01_YOLO_200_Dataset/data.yaml` على المسار المطلق لمجلد البيانات على جهازك. يمكنك طباعته في PowerShell بالأمر `(Resolve-Path '01_YOLO_200_Dataset').Path`. استخدم الشرطات المائلة `/` في قيمة YAML، مثل `path: 'C:/projects/Dongba-OCR/01_YOLO_200_Dataset'`.

```powershell
yolo detect train model=yolov8n.pt data=01_YOLO_200_Dataset/data.yaml epochs=50 imgsz=640 batch=4 device=cpu project=dongba_runs name=train200
```

يحمّل Ultralytics أوزان البداية `yolov8n.pt` عند الحاجة. استخدم `device=0` عند توفر GPU متوافق مع CUDA. في أول تشغيل، تُحفظ أفضل الأوزان في `dongba_runs/train200/weights/best.pt`. عند تكرار التشغيل، استخدم المسار الذي يطبعه Ultralytics.

يشير إعداد البيانات المرفق إلى الصور نفسها للتدريب والتحقق والاختبار، وهو مناسب لتجربة سير العمل. لقياس أداء النموذج على مخطوطات جديدة، خصّص مجموعات صور مستقلة وحدّث مفاتيح `train` و`val` و`test` قبل التدريب.

## تشغيل الكشف والقراءة على صورة

لا يتضمن المستودع أوزان كاشف Dongba بصيغة `.pt`. درّب الكاشف بالخطوات السابقة أو استخدم أوزان Dongba مدرّبة لديك. يحفظ الأمر التالي صورة عليها مربعات الكشف. استبدل `source` بمسار صورة المخطوطة التي تريد تحليلها.

```powershell
yolo detect predict model=dongba_runs/train200/weights/best.pt source=01_YOLO_200_Dataset/images/image_1.jpg device=cpu project=dongba_runs name=predict
```

للحصول على القراءة التقديرية، شغّل المثال التالي في Python من جذر المستودع. يمرّر المثال مربعات YOLO إلى `transcribe_glyphs` ويطبع الرموز مرتبة حسب القراءة.

```python
from ultralytics import YOLO

from dongba_ocr_engine import transcribe_glyphs

model = YOLO("dongba_runs/train200/weights/best.pt")
result = model.predict("01_YOLO_200_Dataset/images/image_1.jpg", device="cpu")[0]
detections = [
    {"bbox": [int(value) for value in coords], "conf": float(confidence) * 100}
    for coords, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())
]
print(transcribe_glyphs(detections, orig_img=result.orig_img)["full_text"])
```

## التدريب البحثي على مرحلتين

يدرّب [`train_pipeline.py`](train_pipeline.py) الكاشف أولًا على صور اصطناعية، ثم يضبطه على مخطوطات حقيقية. يستخدم هذا المسار بيانات Dongba1800 الخارجية. عيّن `BASE_DIR` في سكربتَي التوليد والتدريب إلى جذر البيانات على جهازك، وجهّز المجلدات التالية تحت ذلك الجذر.

- `Train/img` و`Train/gt` لصور المصدر وتعليقاتها التي يقرأها مولّد البيانات الاصطناعية.
- `yolo_detection/data.yaml` لبيانات المخطوطات الحقيقية بعد تجهيزها بتنسيق YOLO وتقسيمها.

```powershell
python generate_synthetic_dataset.py
python train_pipeline.py --stage all --device cpu --batch 4
```

يكتب المولّد `yolo_synthetic/data.yaml` ومجموعتي التدريب والتحقق الاصطناعيتين. أوزان الضبط النهائي تُكتب افتراضيًا تحت `dongba_training/stage2_real_finetune/weights/`.
