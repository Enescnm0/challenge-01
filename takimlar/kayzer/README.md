# T3 Gemstone O1 — 4-TOPS NPU Tabanlı Havadan Havaya Otonom Drone Tespit ve MPC Takip Sistemi

T3 Gemstone O1 (TI AM67A) kartını hem **4-TOPS çift çekirdekli yapay zekâ görev bilgisayarı** hem de **dahili ArduCopter uçuş kontrolcüsü** olarak kullanan, sıfır bulut / sıfır harici bilgisayar bağımlılıklı, gerçek zamanlı havadan havaya drone tespit ve takip sistemi.

## Problem ve kullanım senaryosu

Havadan havaya (air-to-air) otonom insansız hava aracı (İHA) takibinde, hedef quadcopter (S500 / F450 sınıfı) hem gökyüzü hem de ağaç, bina, toprak ve kapalı/karmaşık arka planlar üzerinde yüksek hızda ve değişken ölçeklerde hareket etmektedir. Bu görüntüyü buluta veya yer istasyonuna gönderip işlemek Wi-Fi/telemetri gecikmesi (150–400 ms) ve kopma riski nedeniyle uçuş kararlılığını bozar.

Buna ek olarak standart YOLOv8 modelleri ARM Cortex-A53 CPU üzerinde yalnızca **~1.4 FPS** ile çalıştığından görüntü işleme donmakta ve kapalı çevrim uçuş kontrolü mümkün olmamaktadır. Bu projede:
1. YOLOv8n mimarisi TI AM67A C7x-MMA NPU için tamamen yeniden uyarlanmış (`0 SiLU`, `0 Split`, `3×3+3×3 MaxPool`, 6 ham Detect çıktısı, INT8),
2. **162/162 düğümün tamamı tek bir C7x alt grafiğinde (%100 NPU, 0 CPU)** çalıştırılarak çıkarım hızı **1.4 FPS'ten 66–90 FPS'e (~50× hızlanma)** çıkarılmış,
3. C++17 görev bilgisayarı (ByteTrack + 3B Sanal Gimbal IMU kompanzasyonu + 4 eksenli MPC) ile kart üzerindeki dahili ArduCopter (`udpin:127.0.0.1:14551`) arasında sıfır gecikmeli kapalı çevrim takip kurulmuştur.

## Donanım düzeneği

- **Ana Kart / Uçuş Kontrolcüsü + Görev Bilgisayarı:** T3 Gemstone O1 (TI AM67A / J722S, 4× ARM Cortex-A53 + 2× C7x-MMA 4-TOPS NPU). PREEMPT_RT çekirdeğinde ArduCopter CPU 0–1 çekirdeklerine sabitlenerek görev bilgisayarıyla izole edilmiştir.
- **Kamera:** Sony IMX296 Global Shutter (MIPI CSI-2 / `CSI0`, `1456×1088 SBGGR10` → kalibre 12-bit LUT + Row Destripe + 3DNR ile `704×544 NV12` @ 35+ FPS).
- **Konum ve Kumanda Çevre Birimleri:** Harici GPS modülü (`UART /dev/ttyS6`, 230400 baud), SBUS RC alıcı (`UART /dev/ttyS3`, 100000 baud), telemetri (`UART /dev/ttyS0`), dahili IMU (Roll/Pitch/Yaw @ 30 Hz).
- **Yer İstasyonu İzleme:** TI donanımsal `v4l2h264enc` (`GOP=12`, `1.6 Mbps`) üzerinden 5 GHz Wi-Fi UDP:5000 H.264 RTP canlı HUD yayını (çıkarım ve kontrol tamamen kart üzerinde gerçekleşir; yer istasyonu yalnızca görsel izleme içindir).

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmaktadır.

```bash
# 1. Kurulum (T3 Gemstone O1 uzerinde C++17 4-TOPS NPU motorunu derler)
cd takimlar/kayzer
bash kurulum.sh

# 2. Gercek ucus / canli kamera uygulamasini calistirma (T3 Gemstone O1 uzerinde)
sudo CONF=0.50 bash src/start_real_flight.sh <YER_ISTASYONU_IP> 5000

# 3. test-seti/ ile otomatik degerlendirme (repo kok dizininden; degerlendir.sh'i calistirir)
sudo python3 olcum/calistir.py --takim kayzer
```

## Model

- **Mimari:** TI AM67A C7x-MMA için özelleştirilmiş **YOLOv8n-320 ReLU** (tüm `SiLU` katmanları `ReLU` ile değiştirilmiş, `Split` düğümleri `1×1` birim evrişime, `5×5 MaxPool` katmanları ardışık iki `3×3 MaxPool`'a dönüştürülmüş, Detect başlığı 6 ham çıkışa ayrılmıştır; giriş `1×3×320×320`).
- **Model biçimi:** ONNX (opset 13) + TI AM67A TIDL INT8 derlenmiş ağ dosyaları (`subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`).
- **Model dosyaları:** Doğrudan `model/` klasöründe yer alır (`model/gemstone_o1_tidl_yolov8n_320_relu_npu.onnx` ve `model/tidl_artifacts_am67a_320_relu/` — toplam ~18 MB).
- **Görev türü:** Tek sınıflı nesne tespiti (`quadcopter`) + çok kareli kilitlenme (ByteTrack) ve 4 eksenli MPC görsel takip.
- **Başarım metriği ve gerekçesi:** **`mAP@0.5`** seçilmiştir. Havadan havaya takipte hedef quadcopter'ın hem kaçırılmaması (Recall) hem de ağaç, bina veya yerdeki cisimlere yanlış kilitlenilmemesi (Precision) kritik olduğundan, farklı güven eşiklerindeki kesinlik-duyarlılık dengesini tek ölçütte veren `mAP@0.5` en uygun temel metriktir; operasyonel eşikte (`conf=0.50`) `Precision`, `Recall` ve `F1` ek metrik olarak raporlanır.
- **Eğitim verisi:** Toplam **10.060 eğitim** + **1.104 doğrulama** görseli (`v5-10K`):
  - `5.960` gerçek açık alan / havadan S500–F450 ve açık kaynak UAV görselleri,
  - `3.500` kahverengi ahşap, fayans, dolap, ağaç, toprak ve havadan-zemin arka planları üzerine alfa-maskeli sıkı-kutulu (tight-bbox) sentetik drone görselleri,
  - `600` dronsuz zorlu negatif arka plan karesi (yanlış alarmı sıfırlamak için).
  - YOLO biçiminde tek sınıf (`0: quadcopter`) etiketlenmiştir.
- **Test verisi:** `test-seti/` klasöründe YOLO nesne tespiti biçiminde (`goruntuler/`, `etiketler/`, `siniflar.txt`) **150 adet** görsel bulunur (`100` gerçek açık alan/havadan + `50` kahverengi/karmaşık arka plan). Bu görsellerin tamamı eğitim setinden tamamen ayrılmış doğrulama bölümünden seçilmiştir; eğitimde hiç kullanılmamıştır.
- **Eğitim süreci:** Ultralytics YOLOv8n (`ReLU` dönüşümlü) üzerinde `imgsz=320`, `AdamW`, `lr0=0.0009`, `cos_lr=True`, `box=9.0` ve geniş renk bağımsızlığı (`hsv_h=0.25, hsv_s=0.75, hsv_v=0.55`) ile ince ayar yapılmıştır. Tüm veri üretim, eğitim ve TIDL derleme betikleri `training/` altındadır.
- **Hızlandırıcıya derleme:** `edgeai-tidl-tools` (`11_00_06_00`, `SOC=am67a`) ve `TIDLCompilationProvider` ile `8-bit` (`tensor_bits=8`, `accuracy_level=1`, 5 kalibrasyon iterasyonu) olarak **40 dengeli (20 havadan + 20 kahverengi/iç-mekan)** kalibrasyon karesi kullanılarak derlenmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x-MMA NPU (TIDL):** `162 / 162` düğüm (**%100**, tek alt grafik `subgraph_0`, `0` CPU düğümü).
  - **ARM Cortex-A53 CPU:** `320×320` letterbox + hafif CLAHE ön işleme (`<0.4 ms`), 6 çıktılı DFL + NMS çözümü (`<0.2 ms`), ByteTrack + 4 eksenli analitik MPC (`<0.05 ms`) ve MAVLink v2 iletişimi.
- **Hazır model kullanıldıysa:** Başlangıç mimarisi Ultralytics YOLOv8n (AGPL-3.0) tabanlıdır; ReLU dönüşümü, grafik düzenlemesi ve 10K+ özel veri setiyle ince ayar yapılarak TIDL INT8'e derlenmiştir.

## Sonuçlar

`test-seti/` (`150` karma açık alan + kahverengi/karmaşık arka plan görseli) üzerinde `degerlendir.sh` (`src/degerlendir.py`) ile ölçülen doğruluk sonuçları ve T3 Gemstone O1 donanım ölçümleri:

| Metrik | Değer |
|---|---|
| **mAP@0.5** | **0.8648** |
| **Precision / Recall / F1 (`conf=0.50`)** | **0.9912 / 0.7320 / 0.8421** |
| **T3 Gemstone O1 Çift Çekirdek 4-TOPS NPU Hızı (C++17)** | **66.5 – 90.5 FPS** (`~11–15 ms`) |
| **T3 Gemstone O1 Canlı IMX296 + NPU + MPC + H.264 HUD** | **28 – 35 FPS** (kamera hızıyla sınırlı) |
| **Referans ARM Cortex-A53 CPU (NPU kapalı)** | **~1.4 FPS** (`~714 ms`) |

- **Hız kazanımı:** Modelin tüm katmanlarının (`162/162`) C7x-MMA NPU'ya aktarılması ve Python GIL yerine yerel C++17 çift çekirdekli boru hattına geçilmesiyle çıkarım hızı **~50× artmış**, canlı uçuşta 15 FPS düşüşleri ve Wi-Fi görüntü donmaları tamamen giderilmiştir.
- **Kapalı çevrim motor doğrulaması:** Dış mekan GPS 3D Fix (`13 uydu`, `EKF=OK`) altında `GUIDED` modda pervanesiz testte `2.831` kare boyunca motor PWM çıktıları (`SERVO_OUTPUT_RAW #36`) kaydedilmiş; 7 m geri dengeleme (`vx < 0`) ve `±65 deg/s` yaw yönelmelerinde 4 motorun `1150–1949 µs` aralığında fiziksel olarak doğru yönlerde diferansiyel tepki verdiği doğrulanmıştır.

## Demo videosu

YouTube demo videosu (30–90 saniye, kesintisiz ve kurgusuz T3 Gemstone O1 canlı çalışma çekimi) çekilip yüklendikten sonra bağlantı buraya ve başvuru formuna eklenecektir: https://youtu.be/DEMO_VIDEO_LINKI

## Bu yarışmadaki katkı

Proje, daha önce CPU tabanlı simülasyonda (~1.4 FPS) dar boğaza takılan İHA tespit-takip fikrinin bu yarışma kapsamında **T3 Gemstone O1 (TI AM67A 4-TOPS NPU)** üzerine baştan aşağı taşınması ve gerçek uçuşa hazır hâle getirilmesiyle geliştirilmiştir. Bu yarışma sürecinde:
- YOLOv8n'in TIDL için `0 SiLU / 0 Split / 3×3+3×3 MaxPool` grafik uyarlaması ve `v5-10K` çoklu arka plan eğitimi + 40 karelik dengeli INT8 kalibrasyonu,
- IMX296 Global Shutter kamera için 12-bit kalibreli renk LUT + Row Destripe + 3DNR hızlı ISP,
- Sıfır bağımlılıklı yerel **C++17** çift çekirdekli 4-TOPS NPU + ByteTrack + Sanal Gimbal + 4 eksenli MPC + MAVLink v2 (`ARMED+GUIDED` kilidi, kumanda devralma önceliği, `15 m → 10 m` irtifa tavanı, çıkışta otomatik `LAND`) gerçek uçuş motoru geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod mimarisi, C++17 NPU/MAVLink optimizasyonu, IMX296 ISP renk kalibrasyonu ve dokümantasyon düzenlemesi için yapay zekâ kodlama asistanından (Antigravity / Gemini) yararlanılmıştır. Tüm model eğitimleri, donanım derlemeleri ve canlı T3 Gemstone O1 testleri doğrudan hedef donanım üzerinde doğrulanmıştır.

## Takım ve lisans

- **Takım:** KAYZER (`takimlar/kayzer`)
- **Takım Kaptanı:** `@Enescnm0`
- **Üyeler:** `@TunahanElden`, `@KelesPflyd`, `@Kemalsmsk`, `@berat-bayir`
- **Danışman:** Yok (Üniversite takımı)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8n (https://github.com/ultralytics/ultralytics, AGPL-3.0)
  - ONNX Runtime & TI Edge AI TIDL Tools (`11_00_06_00`, MIT / BSD-3-Clause)
  - OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
  - ArduPilot / ArduCopter (GPLv3)
  - Açık kaynaklı UAV/quadcopter görüntü veri setleri (CC BY 4.0)
