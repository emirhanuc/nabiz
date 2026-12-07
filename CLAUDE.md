# CLAUDE.md

## Proje özeti

**nabiz**: rPPG (remote photoplethysmography) ile kameradan temassız nabız ölçümü.
Portföy projesidir. Üç yöntem ailesi hem **doğruluk** hem **hesaplama maliyeti** açısından karşılaştırılır:

- **Klasik:** CHROM, POS
- **Derin:** 3D-CNN
- **Hibrit:** klasik ve derin yöntemlerin birleşimi

Doğruluk metrikleri: MAE, RMSE, Pearson r (BPM).
Maliyet metrikleri: ms/kare, FLOPs, parametre sayısı.

Çıktılar:
1. Gerçek zamanlı webcam demosu
2. IEEE formatında makale (`paper/`)

## Klasör yapısı

```
configs/            YAML parametre dosyaları
data/               veri setleri (git'e girmez)
experiments/        deney çıktıları, loglar, modeller (git'e girmez)
notebooks/          keşif ve analiz notebook'ları
paper/              IEEE makale kaynakları (LaTeX)
src/nabiz/
  vision/           yüz tespiti, ROI çıkarımı
  signal/           filtreleme, detrend, spektral analiz
  methods/          CHROM, POS, 3D-CNN, hibrit
  eval/             metrikler, benchmark
  demo/             gerçek zamanlı demo
scripts/            analiz ve benchmark scriptleri (paketi kullanır)
tests/              pytest testleri
```

## Kurallar

- **Python 3.11**, `src` layout. Paket `pip install -e .` ile editable kurulur.
- Her fonksiyon ve sınıfta **type hint** ve **docstring** zorunludur.
- `signal/` ve `methods/` içindeki sinyal fonksiyonları **saf** olmalıdır: I/O, global durum ve yan etki içermez, aynı girdiye aynı çıktıyı verir. Her biri **pytest** ile test edilir.
- **Parametreler `configs/*.yaml`'dan** okunur. Koda sabit sayı (pencere uzunluğu, bant sınırları, FPS vb.) gömülmez.
- `data/` ve `experiments/` **git'e girmez** (yalnızca `.gitkeep`).
- PyTorch `requirements.txt`'de yoktur. Kullanıcı kendi CUDA sürümüne göre elle kurar.
- **Her adımda önce plan sun ve kullanıcının onayını bekle.** Onay gelmeden kod yazma.

## Komutlar

```powershell
.venv\Scripts\Activate.ps1          # ortamı aktifleştir
pytest                              # testler
python -m nabiz.demo.webcam_test    # webcam + FPS testi
python -m nabiz.demo.roi_viewer     # yüz takibi + ROI + ham RGB (s: .npz kaydet, m: deri maskesi)
python -m nabiz.demo.live_bpm       # canlı BPM + güven (1/2/3: yöntem, c: kamera ayarları)
python scripts/analyze_recording.py experiments/raw/X.npz --ref-bpm 72   # GREEN/CHROM/POS + maske karşılaştırması
python scripts/make_synthetic_recording.py --bpm 72 [--illum-amp 0.02]   # kamerasız deneme kaydı
python scripts/benchmark_fft.py     # O(N²) DFT vs radix-2 FFT vs numpy
python scripts/benchmark_detrend.py # Tarvainen: yoğun O(N³) vs seyrek bantlı O(N)
python scripts/simulate_live.py     # LiveEstimator takip davranışı (sentetik senaryolar)
```

## Notlar

- Ham RGB dizileri her zaman **RGB** kanal sırasındadır (OpenCV'nin BGR'si değil); şekil `(T, n_roi, 3)`.
- Zaman damgası `t` kare okunduğu andır (`cap.read()` sonrası `perf_counter`), işlem sonrası değil.
- MediaPipe modeli `models/face_landmarker.task` (git dışı); `mediapipe` yalnızca `FaceTracker` içinde import edilir, testler ona bağımlı değildir.
- Ortak yardımcılar: `nabiz.config` (YAML + proje kökü), `nabiz.demo.camera` (kamera açma, AE/AWB, FPS).
- Ortak işleme hattı `nabiz.pipeline`: ROI birleştirme → NaN interpolasyonu → sabit fs → yöntem → Tarvainen detrend → sıfır fazlı bant geçiren → Welch → BPM + SNR. Yöntem karşılaştırmasında tüm yöntemlere aynı son işlem uygulanır.
- Yöntem arayüzü: `(rgb (T, 3), fs) -> bvp (T,)`; parametreler `nabiz.methods.get_method(name, cfg)` ile bağlanır.
- Asıl doğruluk metriği `snr_ref_db` (referans nabızda SNR, de Haan 2013); `snr_db` tahmin edilen tepede ölçülür ve yanlış tepede de yüksek çıkabilir.
- Sentetik veri `nabiz.eval.synthetic`; sentetik `.npz` dosyaları `synthetic=True` taşır ve grafiklerde "SENTETİK" yazar.
- Kare işleme `nabiz.vision.frame_processor.FrameProcessor` (demolar ortak kullanır; izleyici enjekte edilebilir, testlerde sahte). Maske varyantları `extract_variants` ile **her zaman** ikisi birden hesaplanır; `m` tuşu yalnızca aktif varyantı seçer. `skin_coverage` %100 ise iki varyantın aynı olması beklenen davranıştır.
- Kamera AE/AWB durumu dört değerli: `auto` / `ok` / `uncertain` / `failed` (`classify_control`). Değer okunamıyorsa (`-1`) ya da `set`'ten önce zaten hedefteyse `uncertain`.
- Canlı kestirim `nabiz.live.LiveEstimator`: zamanlama kare zaman damgalarına bağlı (deterministik), tampon ham RGB tutar (yöntem değişiminde ısınma yok). Takip `nabiz.signal.tracking`: gerçek yerel maksimumla kısıtlı tepe seçimi (harmonik 2x/0.5x reddi, güç oranlı yeniden kilitlenme) + skaler Kalman.
- Sıfır dolgu (`nfft`) gerçek frekans çözünürlüğünü (1/W Hz) artırmaz, yalnızca enterpole eder; tepe konumu parabolik interpolasyonla inceltilir.
- Güven eşikleri (`live.confidence`) tahmini; referans PPG'li veriyle (UBFC) kalibre edilecek.
