# Ovoz Aniqlash — Speech Command Recognition

Ushbu loyiha audio (`.wav`) fayllardagi qisqa ovoz buyruqlarini
(**yes, no, up, down, left, right, on, off, go, stop**) avtomatik
aniqlaydigan klassifikatsiya modelini o'qitadi va undan foydalanib
yangi audio fayllar bo'yicha bashorat qiladi.

## ⚠️ Nima uchun `voice.py` almashtirildi?

Yuklangan arxivda ikkita mos kelmaydigan narsa bor edi:

1. **`data/speech_commands/`** — Google Speech Commands uslubidagi dataset:
   10 ta klass (`yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`,
   `go`, `stop`), har birida 50 tadan 1 soniyalik `.wav` fayl (jami 500 ta).
2. **`voice.py`** — bu esa umuman boshqa loyihaning kodi bo'lib chiqdi:
   u aslida **BirdCLEF 2026** (Kaggle qushlar ovozini klassifikatsiya
   qilish musobaqasi) uchun yozilgan inferens skripti edi. U:
   - `/kaggle/input/...` kabi faqat Kaggle muhitida mavjud bo'lgan yo'llarga bog'liq edi;
   - repoda umuman yo'q bo'lgan oldindan o'qitilgan model checkpointlarini (`.pt` fayllar) talab qilardi;
   - 234 ta qush turini bashorat qilishga mo'ljallangan edi, sizdagi 10 ta ovoz buyrug'i bilan hech qanday aloqasi yo'q;
   - `timm`, `torchaudio` kabi loyihada ishlatilmaydigan qo'shimcha kutubxonalarga muhtoj edi.

   Ya'ni bu skript sizning `data/speech_commands` datasetingiz bilan
   **ishlay olmasdi** — na fayl yo'llari, na model, na klasslar mos kelardi.

**Qaror:** `voice.py` o'rniga, aynan sizdagi datasetga mos, to'liq ishlaydigan
va mahalliy kompyuterda (Kaggle'siz) ishga tushadigan yangi
ovoz buyrug'ini aniqlash tizimi yozildi (`src/` papkasida). Asl fayl
tarix sifatida `notebooks_legacy/birdclef_2026_inference_ORIGINAL.py`
nomi bilan saqlab qo'yildi.

## 📁 Loyiha tuzilishi

```
ovoz-aniqlash/
├── data/
│   └── speech_commands/       # 10 ta klass, har birida 50 ta .wav fayl
│       ├── yes/
│       ├── no/
│       ├── up/
│       ├── down/
│       ├── left/
│       ├── right/
│       ├── on/
│       ├── off/
│       ├── go/
│       └── stop/
├── src/
│   ├── dataset.py             # datasetni o'qish/ro'yxatlash
│   ├── features.py            # MFCC asosidagi feature extraction
│   ├── train.py                # modelni o'qitish va baholash
│   └── predict.py              # bitta .wav fayl uchun bashorat qilish
├── models/                     # o'qitilgan model shu yerga saqlanadi (git'ga qo'shilmaydi)
├── notebooks_legacy/           # asl (mos kelmagan) voice.py — faqat tarix uchun
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ O'rnatish

```bash
git clone https://github.com/<username>/ovoz-aniqlash.git
cd ovoz-aniqlash

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## 🧠 Model haqida

- **Feature extraction:** har bir audio faylning 40 ta MFCC koeffitsienti
  hisoblanadi (mean + std), shu bilan birga spektral markaz va
  zero-crossing rate qo'shiladi — jami 84 o'lchamli feature vektor.
- **Model:** `RandomForestClassifier` (scikit-learn), 300 ta daraxt.
- **Train/Test bo'linishi:** 80% / 20%, stratifikatsiya bilan (har bir
  klassdan mutanosib ravishda).
- Kichik hajmdagi dataset (500 ta namuna) uchun bu klassik yondashuv
  chuqur neyron tarmoqlarga qaraganda tezroq va barqarorroq ishlaydi.

## ▶️ Ishga tushirish

### 1. Modelni o'qitish

```bash
python -m src.train
```

Bu buyruq:
- barcha `.wav` fayllardan feature chiqaradi,
- modelni o'qitadi va test to'plamida aniqlikni chop etadi,
- `models/voice_command_model.joblib`, `models/scaler.joblib`,
  `models/label_encoder.joblib` fayllarini,
- va `models/confusion_matrix.png` grafigini saqlaydi.

Namuna natija (dataset tarkibiga qarab farq qilishi mumkin):

```
Test aniqligi (accuracy): 89.00%
```

### 2. Yangi audio fayl uchun bashorat qilish

```bash
python -m src.predict data/speech_commands/stop/0005.wav
```

Natija:

```
Fayl: data/speech_commands/stop/0005.wav
Bashorat qilingan buyruq: 'stop' (ishonch: 74.0%)
```

> ℹ️ `predict.py` ishlashi uchun avval `train.py` orqali model
> o'qitilgan va `models/` papkasida saqlangan bo'lishi kerak.

## 🛠️ Ishlatilgan texnologiyalar

- **Python 3.11**
- **librosa**, **soundfile** — audio yuklash va MFCC feature extraction
- **scikit-learn** — RandomForestClassifier, train/test split, metrikalar
- **matplotlib** — confusion matrix vizualizatsiyasi
- **joblib** — model va boshqa obyektlarni saqlash/yuklash

## 📄 Litsenziya

Ushbu loyiha ta'lim maqsadida (o'quv topshirig'i sifatida) yaratilgan.
"# Voice-Recognition" 
