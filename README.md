# nabiz

Kameradan temassız nabız ölçümü (rPPG). Klasik (CHROM, POS), derin (3D-CNN) ve hibrit yöntemler
**doğruluk** ve **hesaplama maliyeti** açısından karşılaştırılır.

Çıktılar: gerçek zamanlı webcam demosu ve IEEE formatında makale.

## Kurulum

Python 3.11 gerekir.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

PyTorch, CUDA sürümüne uygun komutla ayrıca kurulmalıdır: <https://pytorch.org/get-started/locally/>

MediaPipe FaceLandmarker modeli (git'e girmez):

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -OutFile models/face_landmarker.task
```

## Kullanım

```powershell
pytest                              # testler
python -m nabiz.demo.webcam_test    # webcam + FPS testi (çıkış: q / ESC)
python -m nabiz.demo.roi_viewer     # yüz takibi + ROI + ham sinyal (s: kaydet, m: deri maskesi)
python -m nabiz.demo.live_bpm       # canlı BPM + güven skoru (1/2/3: yöntem, c: kamera ayarları)
python scripts/analyze_recording.py experiments/raw/X.npz --ref-bpm 72   # GREEN / CHROM / POS analizi
python scripts/benchmark_fft.py     # DFT ve FFT süre karşılaştırması
```

| Yöntem | Kaynak |
|---|---|
| GREEN | Verkruysse et al., Optics Express 2008 |
| CHROM | de Haan & Jeanne, IEEE TBME 2013 |
| POS | Wang et al., IEEE TBME 2017 |

## Yapı

| Klasör | İçerik |
|---|---|
| `configs/` | YAML parametre dosyaları |
| `src/nabiz/vision` | yüz tespiti, ROI |
| `src/nabiz/signal` | filtreleme, spektral analiz |
| `src/nabiz/methods` | CHROM, POS, 3D-CNN, hibrit |
| `src/nabiz/eval` | metrikler, benchmark |
| `src/nabiz/demo` | gerçek zamanlı demo |
| `scripts/` | analiz, benchmark |
| `notebooks/` | analiz |
| `paper/` | IEEE makale |
| `data/`, `experiments/` | git dışı veri ve çıktılar |

## Lisans

MIT, bkz. [LICENSE](LICENSE).
