# Değişen Trafikte Asansör Grup Kontrolü

Birden fazla asansörü olan bir binada, trafik gün içinde değişirken (sabah, öğle, akşam, gece) asansörleri hangi yöntem en iyi yönetir? Bu projede klasik kuralları, evrimsel optimizasyonu ve yapay zekâyı simülasyonda karşılaştırıyoruz.

İstinye Üniversitesi Bilgisayar Mühendisliği bitirme projesi. Çalışma sürüyor.

![Ayrıntılı simülatör: sabah yoğunluğunda dört asansör](docs/gorseller/simulator.png)

## İlk sonuçlar

Ortalama bekleme süresi, saniye. 12 kat, 4 asansör, 31 tekrar.

| Yöntem | Sabah | Öğle | Akşam | Gece | Ofis günü |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rastgele | 44,0 | 28,0 | 24,5 | 12,3 | 43,3 |
| En yakın asansör | 9,8 | 14,2 | 16,2 | 6,1 | 12,3 |
| ETA (en erken varacak asansör) | 8,8 | 12,2 | 14,2 | 5,8 | 10,6 |
| ETA + boş asansör lobiye döner | **5,4** | 12,6 | 14,2 | 9,4 | 10,8 |
| ETA, kararını 10 saniyede bir güncelleyen | 8,5 | 10,4 | 13,4 | 5,8 | 9,8 |
| Yapay zekâ, kişi sayısını bilmeyen | 8,3 | **9,2** | 12,0 | **5,7** | **9,1** |
| Yapay zekâ, kişi sayısını bilen | 8,4 | **9,2** | **11,9** | **5,7** | **9,1** |

- **Tek bir yöntem her saatte en iyi değil.** Lobiye park sabah kazanıyor, gece kaybediyor ve sabah ETA'dan yaklaşık %64 fazla enerji harcıyor.
- **Yapay zekâ ofis gününde ETA'dan yaklaşık %14 daha az bekletiyor.** Kazancın yarısı kararı güncellemekten geliyor.
- **Katta kaç kişi beklediğini bilmek normal yoğunlukta fark yaratmadı.** İki yapay zekânın bekleme süreleri arasında anlamlı fark yok.

Referans makalenin (Vodopija vd., 2022) sonuçlarını da yeniden ürettik. NSGA-II hypervolume değerleri, 31 koşu:

| Bina | Bizim sonuç | Makale |
| --- | ---: | ---: |
| C1 (5 kat, 1 asansör) | 1,186 | 1,19 |
| C2 (5 kat, 2 asansör) | 1,106 | 1,10 |
| C3 (5 kat, 3 asansör) | 1,052 | 1,05 |

Biz koşu başına 10.000 çevrim kullandık, makale 100.000 kullanıyor.

## Kurulum

Python 3.14 ve macOS üzerinde denendi.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python gorsel3d.py
```

Tarayıcıda üç sekmeli arayüz açılır:

- **Ayrıntılı simülatör:** Yöntemi ve trafiği seçip asansörleri 3D izleyin.
- **S-Ring:** Referans makalenin modelini izleyin, NSGA-II'yi düğmeyle başlatın.
- **Sonuçlar:** Tabloları ve grafikleri görün, yeniden veri toplayın, Excel olarak indirin.

![S-Ring sekmesi: Pareto cephesinden seçilen politika çalışıyor](docs/gorseller/sring.png)

## Deneyleri tekrarlamak

| Komut | Ne yapar |
| --- | --- |
| `python veri_topla.py` | Yukarıdaki karşılaştırma tablosu (31 tekrar) |
| `python sring_deney_h1.py --configs C1 C2 C3 --runs 31 --cycles 10000` | Makalenin yeniden üretimi |
| `python sring_deney_h2.py --config C3` | S-Ring'de değişen trafik |
| `python sring_deney_h3_h4.py --config C3` | Trafik tanıma, tahmin ve uyum stratejileri |
| `python yapay_zeka_egit.py` | Yapay zekâyı yeniden eğitir (eğitilmiş hâli depoda var) |
| `python -m pytest -q` | Testler |

Sonuçlar `results/` klasörüne yazılır. Rastgelelik seed ile sabitlendiği için deneyler tekrarlanabilir.

## İki simülatör

| | S-Ring | Ayrıntılı simülatör |
| --- | --- | --- |
| Amaç | Makaleyle karşılaştırma, hızlı deney | Gerçeğe daha yakın koşullar |
| Karar | Bu katta dur ya da geç | Bu çağrıya hangi asansör gitsin |
| Yolcu | Var ya da yok | Kuyruk, hedef kat, kabin kapasitesi |
| Zaman | Soyut adım | Saniye |
| Kod | `asansor_sim/sring/` | `asansor_sim/simulator.py` |

Dosyaların tek tek açıklaması, kurallar ve kod örnekleri: [Teknik ayrıntılar](docs/AYRINTILAR.md)

## Sınırlar

- Trafik gerçek bir binadan ölçülmedi, bizim varsayımımızdır.
- Enerji yaklaşık bir modelle hesaplanır ve yalnızca yöntemleri karşılaştırmak içindir.
- Ayrıntılı simülatörde şimdilik tek bina boyutu denendi.
- DQN denendi ama ETA'yı geçemedi. Tablodaki yapay zekâ nöroevrimle (CMA-ES) eğitildi.

## Yapılacaklar

- [ ] Uyum stratejilerini 31 tekrarla ve 20 katlı binada karşılaştırmak
- [ ] S-Ring'de DQN eğitmek
- [ ] MOEA/D, DEMO, MOPSO ve MTS'yi eklemek
- [ ] S-Ring'de kazanan yöntemi ayrıntılı simülatöre uyarlamak

## Kaynak ve lisans

S-Ring çekirdeği, Vodopija ve arkadaşlarının [egccmop](https://github.com/vodopijaaljosa/egccmop) kodunun Python'a aktarımıdır:

> A. Vodopija, J. Stork, T. Bartz-Beielstein, B. Filipič. *Elevator group control as a constrained multiobjective optimization problem.* Applied Soft Computing, 2022. [doi:10.1016/j.asoc.2021.108277](https://doi.org/10.1016/j.asoc.2021.108277)

O kod GPL lisanslı olduğu için bu depo da [GPL-3.0](LICENSE) ile paylaşılır. 3D sahne [Three.js](https://threejs.org) kullanır (MIT, lisansı `asansor_sim/web/vendor/` içinde).
