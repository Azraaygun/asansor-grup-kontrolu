# H3 + H4 (C3: 5 kat, 3 asansör, p = 0.1)

## H3 — Trafik tanıma (4 sınıf: sabah, öğle, akşam, gece)

| Model | Doğruluk | Makro F1 |
| --- | --- | --- |
| YSA (MLP) | 0.972 | 0.972 |
| Rastgele orman | 0.976 | 0.976 |

## H3 — 5 pencere sonrası toplam geliş hızı tahmini (MAE, küçük = iyi)

| Model | MAE |
| --- | --- |
| Son değer | 0.1123 |
| Rastgele orman | 0.0839 |
| YSA (MLP) | 0.0868 |
| ARIMA | 0.0851 |
| LSTM | 0.0834 |

## H4 — Uyum stratejileri, gün senaryosu (kademeli + gürültü), 10 yeni test tohumu

Hypervolume, test tohumlarının hepsinde kısıtı (en fazla 4 atlama) sağlayan adaylardan hesaplanır.

| Yöntem | HV (büyük = iyi) | Kısıtı sağlayan aday (%) | 4'ten fazla atlanan yolcu (%) | Optimizasyon süresi (s) |
| --- | --- | --- | --- | --- |
| Taban: sabit trafik için optimize (perceptron) | 1.0982 | 57 | 0.003 | 23 |
| Strateji 1: kütüphane, gerçek tip (oracle) | 1.0985 | 71 | 0.003 | 75 |
| Strateji 1: kütüphane, rastgele orman tanıyıcı (doğruluk %98) | 1.0987 | 67 | 0.003 | 75 |
| Strateji 1: kütüphane, %10 tanıma hatası | 1.0977 | 57 | 0.008 | 75 |
| Strateji 1: kütüphane, %30 tanıma hatası | 1.0903 | 38 | 0.018 | 75 |
| Strateji 1: kütüphane, geçişi %5 gün geç fark ediyor | 1.0823 | 33 | 0.021 | 75 |
| Strateji 2: trafiğe duyarlı MLP (4 gizli nöron) | 1.0900 | 35 | 0.005 | 36 |

Notlar:
- Strateji 3 (derin pekiştirmeli öğrenme) ortamı hazır; eğitim uzun sürdüğü için ayrı betikle çalıştırılır.
- Bütçe: makaledeki (2000·kat) değerlendirme / optimizasyon; simülasyon 20,000 çevrim.
