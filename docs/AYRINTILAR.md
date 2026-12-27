# Teknik ayrıntılar

[← README](../README.md)

İki simülatör içerir:

1. **S-Ring çerçevesi** (`asansor_sim/sring/`) — raporun çekirdeği (H1–H5). Vodopija vd. (2022)
   modelinin Python'a birebir aktarımı, dinamik trafik, NSGA-II, trafik tanıma/tahmin ve üç uyum stratejisi.
2. **Ayrıntılı simülatör** (`asansor_sim/simulator.py`) — raporun ek hedefi H8: gerçek saniye, yolcu
   hedefleri, kapasite, kapı süreleri; 2D ve 3D canlı arayüz.

## Rapordaki hedeflerle eşleşme

| Hedef | Nerede | Durum |
| --- | --- | --- |
| H1 — S-Ring'i Python'da kurmak ve makaleyi yeniden üretmek | `sring/core.py`, `sring/model.py`, `sring/optimize.py`, `sring_deney_h1.py` | Hazır. Orijinal C++ ile birebir aynı (test). C1–C3 HV makaleyle aynı |
| H2 — Dinamik trafik (sabah, öğle, akşam, gece; ani/kademeli geçiş; gürültü) | `sring/traffic.py`, `sring_deney_h2.py` | Hazır. Toparlanma süresi ölçülüyor |
| H3 — Trafik tanıma ve kısa vadeli tahmin (YSA, LSTM, ARIMA, rastgele orman) | `sring/recognition.py`, `sring_deney_h3_h4.py` | Hazır. Doğruluk, F1, MAE; tanıma hatasının kontrol etkisi |
| H4 — Üç uyum stratejisi | `sring/strategies.py`, `sring/rl_env.py`, `sring_rl_egit.py`, `sring_deney_h3_h4.py` | Kütüphane + geçiş, trafiğe duyarlı MLP, DQN (atlama kalkanıyla) hazır |
| H5 — En iyi yaklaşımı seçmek ve raporlamak | tüm deney betikleri `results/` altına tablo ve grafik yazar | Deneyler tam ölçekte çalıştırılınca |
| Başarı ölçütleri (3.3) | HV, IGD+, kısıt ihlal oranı, toparlanma süresi, doğruluk/F1, MAE, hesaplama süresi, Wilcoxon + Benjamini-Hochberg | Hepsi var |
| H6 — MOEA/D, DEMO, MOPSO, MTS | — | Henüz yok (ek hedef) |
| H7 — Çevrim içi yeniden optimizasyon | — | Henüz yok (ek hedef) |
| Görsel arayüz | `gorsel3d.py`, `asansor_sim/web/`, `sring/live.py`, `sring/ui_controller.py` | S-Ring ve ayrıntılı simülatör için 3D arayüz |
| H8 — Ayrıntılı simülatörde ek deneyler | `asansor_sim/simulator.py`, `gorsel3d.py` | Simülatör hazır; S-Ring stratejilerinin aktarımı yok |

## Veri toplama ve sonuçları görme

```bash
python gorsel3d.py             # tarayıcıda "Sonuçlar" sekmesi -> "31 tekrar" düğmesi
python veri_topla.py           # aynı iş terminalden (31 tekrar)
python veri_topla.py --sring   # ayrıca S-Ring deneyleri (uzun sürer)
```

Dosyalar `results/veri/` altında: `veriler.xlsx` (Özet, Koşular, İstatistik, Kat-saat, Yolcular), `kosular.csv`, `yolcular.csv`.

## Yapay zekâ: katta kaç kişi beklediğini bilmek işe yarıyor mu?

`asansor_sim/yapay_zeka.py` iki ajan içerir; ağları ve eğitimleri aynıdır, yalnızca biri katlardaki kişi sayısını görür.
Eğitim nöroevrimle (CMA-ES) yapılır, eğitilmiş ağlar `asansor_sim/modeller/` içindedir. Yeniden eğitmek için:

```bash
python yapay_zeka_egit.py                      # iki ajan x 3 eğitim (2 çekirdekte ~30 dk)
python yapay_zeka_egit.py --nesil 100 --tekrar 1
```

DQN de denendi (iki kurulum, ~200-300 bin adım) ama ETA'yı geçemedi; bu yüzden nöroevrim kullanıldı.

## Görsel arayüz (üç sekme)

```bash
python gorsel3d.py            # tarayıcıda açılır; üstte üç sekme var
python gorsel3d.py --sring    # doğrudan S-Ring sekmesi
```

**S-Ring (rapor çekirdeği) sekmesi**

- Bina (C1–C9), trafik senaryosu (sabit p / gün: ani, kademeli, kademeli + gürültü) ve politika seçilir.
- 3D binada asansörler S-Ring halka kuralıyla hareket eder; rozetlerde her **DUR / GEÇ** kararı parlar.
- Bekleyen yolcunun rengi kaç kez atlandığını gösterir (beyaz 0–1, sarı 2–3, turuncu 4, **kırmızı 5+ = kısıt ihlali**).
- **NSGA-II ile Pareto cephesi bul**: optimizasyon arka planda çalışır, cephe canlı oluşur, HV makaledeki
  Tablo 5 değeriyle yan yana gösterilir. Cepheden bir noktaya **tıklayınca** o politika çalışır; yeşil halka
  çalışan politikanın canlı (f1, f2) değeridir.
- **Politika kütüphanesi oluştur**: 4 trafik tipi için ayrı cephe bulunur; kaydırıcı bekleme ↔ durma tercihini seçer.
- Sağ panel: f1, f2, en fazla atlama, ihlal oranı, trafik şeridi, bekleme grafiği, son kararlar.

**Ayrıntılı simülatör sekmesi**: H8 simülatörü (gerçek saniye, hangi asansör gitsin kararı), aşağıda anlatılıyor.

## S-Ring çerçevesi — hızlı başlangıç

```bash
pip install -r requirements.txt
python -m pytest -q                                          # 33 test (C++ ile birebir karşılaştırma dahil)
python sring_deney_h1.py --configs C1 C2 C3 --runs 31        # H1: makale ayarı (100.000 çevrim)
python sring_deney_h1.py --configs C3 --runs 5 --cycles 10000   # H1: hızlı deneme
python sring_deney_h2.py --config C3                         # H2: dinamik trafik + toparlanma süresi
python sring_deney_h3_h4.py --config C3                      # H3 + H4: tanıma/tahmin + stratejiler
python sring_rl_egit.py --config C3 --steps 200000           # H4 strateji 3: DQN
```

```python
from asansor_sim.sring import CONFIGS, simulate
from asansor_sim.sring.traffic import gun
cfg = CONFIGS["C3"]                                   # 5 kat, 3 asansör, p = 0.1 (makale Tablo 2)
w = [0.1] * (2 * cfg.n_nodes)                         # perceptron ağırlıkları
r = simulate(cfg, w, cycles=20000, traffic=gun("kademeli").table(cfg, 20000))
print(r.f1, r.f2, r.max_skips, r.violation_rate)
```

### Önemli notlar

- **Hesaplama süresi:** S-Ring numba ile derlenir ve tüm işlemci çekirdeklerini kullanır. Makale ayarında
  (100.000 çevrim) bir NSGA-II koşusu 2 çekirdekte C1–C3 için ~2 dk, C4–C6 için ~30 dk, C7–C9 için ~3,5 saat
  sürer. 31 koşu × 9 konfigürasyon için çok çekirdekli bir bilgisayar (ya da `--cycles 10000`) gerekir.
- **Gürültülü değerlendirme:** Makaledeki gibi her çözüm tek bir simülasyonla ölçülür. Cephenin uç noktaları
  şans eseri "uygun" görünebilir; seçilen politikaları yeni tohumlarla yeniden test edin (H2/H4 betikleri bunu yapar).
- **S-Ring sınırlılığı:** Her düğüm en fazla bir bekleyen tutar. Büyük binada (20+ kat) sabah trafiğinin
  büyük kısmı tek düğüme (giriş katı ▲) düştüğünde olasılık 0,95 sınırına takılır; yukarı tepe tam temsil edilemez.
- **Lisans:** `sring/core.py`, Vodopija vd.'nin GPL-3 lisanslı `egccmop` kodunun aktarımıdır
  (https://github.com/vodopijaaljosa/egccmop). Kodu paylaşırken GPL-3 koşulları geçerlidir ve kaynak belirtilmelidir.

---

# Ayrıntılı simülatör (H8)

## S-Ring'den (Vodopija vd.) farkı

| S-Ring'deki eksik | Bu simülatörde |
| --- | --- |
| Yolcu gelme olasılığı sabit | Saate göre değişen trafik: sabah, öğle, akşam (`TrafficProfile.office_day`) |
| Her kata eşit olasılıkla yolcu gelir | Giriş (zeminden yukarı), çıkış (zemine) ve katlar arası oranları ayrı |
| Katta en fazla 1 yolcu (var/yok) | Her katta, her yön için kuyruk |
| Yolcunun hedef katı yok | Her yolcunun başlangıç ve hedef katı var, yolculuk süresi ölçülür |
| Kapasite yok | Kabin kapasitesi; dolu asansör yolcuyu alamaz, çağrı yeniden atanır |
| Zaman soyut adım | Gerçek saniye: kat arası seyir, kapı açılma/kapanma, kişi başı biniş |
| Asansörler tek yönde, durmadan döner | İki yönlü hareket, iş yoksa boşta bekler |
| Karar: "bu katta dur / geç" | Karar: "bu çağrıya hangi asansör gitsin" (gerçek grup kontrolü problemi) |
| Enerji = duruş sayısı | Mesafe, yük dengesizliği ve duruşa göre yaklaşık enerji (kWh) |
| Bekleme = bekleyen durak oranı | Saniye cinsinden ortalama, %95'lik dilim, en uzun bekleme, >60 s oranı |
| Seed kontrolü yok | Tüm rastgelelik seed ile kontrol edilir, deneyler tekrarlanabilir |

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```python
from asansor_sim import BuildingConfig, TrafficProfile, Simulator, ETAPolicy

cfg = BuildingConfig(n_floors=12, n_cars=4, capacity=13)
sim = Simulator(cfg, TrafficProfile.office_day(), seed=1)
print(sim.run(ETAPolicy()))
```

### 3D görsel arayüz (önerilen)

```bash
python gorsel3d.py                          # tarayıcıda 3D sahne açılır
python gorsel3d.py --katlar 20 --asansor 6  # farklı bina
```

Simülasyon Python'da çalışır, tarayıcı 3D sahneyi çizer (Three.js paketin içinde, internet gerekmez).
Kapatmak için terminalde **Ctrl+C**.

- Her asansörün kendi rengi var (A1 mavi, A2 turuncu, A3 yeşil, A4 sarı…).
- Katta bekleyen insanlar, onları almaya **atanmış asansörün renginde** ve o asansörün önünde durur.
  Etiket: `▲ 5 → A2` = bu katta yukarı çıkmak isteyen 5 kişi var, A2 gönderildi.
- Kabindeki beyaz figürler yolcular; kuyunun arkasındaki parlayan noktalar kabinin gideceği katlar.
- Sağ panel: anlık ölçümler, trafik eğrisi, bekleyen kişi grafiği ve politikanın son kararları.
- Fare: sol tık döndür, sağ tık kaydır, tekerlek yakınlaş. **Boşluk** tuşu başlat/durdur.

### 2D basit arayüz

Asansörleri canlı izlemek için görsel arayüz:

```bash
python gorsel.py                         # 12 kat, 4 asansör
python gorsel.py --katlar 20 --asansor 6 # farklı bina
```

Pencerede politika ve senaryo seçilir, **Başlat** ile simülasyon akar, **Hız** ile hızlandırılır.
Gri kutu = boşta, mavi = hareket, yeşil = kapı açık; kutudaki sayı içerideki yolcu,
soldaki ▲/▼ sayıları o katta bekleyenler.

Deneylerin hepsini çalıştırıp tablo ve grafik üretmek için:

```bash
python run_experiments.py      # ~25 saniye
python -m pytest -q            # tüm testler
```

## Dosyalar

| Dosya | İçerik |
| --- | --- |
| `asansor_sim/config.py` | Bina parametreleri (kat, asansör, kapasite, süreler, enerji katsayıları) |
| `asansor_sim/traffic.py` | Dinamik trafik profilleri |
| `asansor_sim/simulator.py` | Simülasyon çekirdeği ve ölçümler |
| `asansor_sim/policies.py` | Rastgele, En yakın asansör, ETA politikaları |
| `asansor_sim/env.py` | RL için Gymnasium ortamı |
| `tests/test_simulator.py` | Doğruluk testleri |
| `run_experiments.py` | Karşılaştırma deneyi, tablo ve grafik |
| `gorsel.py` | Basit 2D canlı arayüz (matplotlib) |
| `gorsel3d.py` | 3D arayüz sunucusu |
| `asansor_sim/web/` | 3D sahne (HTML + Three.js) |

## Varsayılan bina ve kurallar

- 12 kat, 4 asansör, 13 kişilik kabin, kat arası 2 s, kapı açılma 2 s, kapanma 3 s, kişi başı biniş 1 s.
- Asansörler "toplayıcı kontrol" kuralıyla hareket eder: gittiği yönde hedef kaldıkça devam eder, kalmayınca döner.
- Kapısı açık ve aynı yöne giden bir asansör varsa yeni gelen yolcu hemen biner.
- Enerji modeli yaklaşıktır ve sadece politikaları karşılaştırmak içindir. Gerçek bir asansörün kWh değeri değildir.

## Yapay zekâ (RL) ortamı

`ElevatorDispatchEnv` her yeni kat çağrısında bir karar ister:

- **Gözlem:** her asansörün katı, yönü, durumu, doluluğu, hedef sayısı ve çağrıya tahmini varış süresi; çağrının katı ve yönü; tüm kuyruklar; günün saati; trafik yoğunluğu.
- **Aksiyon:** hangi asansör (0 … n−1).
- **Ödül:** iki karar arasında biriken toplam beklemenin eksisi. `energy_weight > 0` verilince enerji de eklenir ve problem, Vodopija'daki gibi iki hedefli olur.

```python
from asansor_sim.env import ElevatorDispatchEnv
env = ElevatorDispatchEnv(energy_weight=0.0)
obs, info = env.reset(seed=0)
obs, reward, done, truncated, info = env.step(env.action_space.sample())
```
