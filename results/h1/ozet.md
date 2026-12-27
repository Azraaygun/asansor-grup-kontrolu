# H1 — Yeniden üretim özeti

31 koşu, 10,000 çevrim, makaledeki NSGA-II ayarları ve bütçe (fe = 2000·kat).
Makale değerleri: Vodopija vd. (2022) Tablo 5 (HV) ve Tablo 6 (IGD+), 31 koşu, 100.000 çevrim.

| Konf. | Algoritma | HV (bizim) | HV (makale) | IGD+ (bizim) | IGD+ (makale) | Süre/koşu (s) |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | NSGA-II | 1.186 ± 0.000 | 1.19 ± 0.00 | 0.0006 ± 0.0002 | 0.0007 | 1 |
| C1 | RS | 1.186 ± 0.001 | 1.19 ± 0.00 | 0.0008 ± 0.0003 | 0.0011 | 1 |
| C2 | NSGA-II | 1.106 ± 0.001 | 1.10 ± 0.00 | 0.0015 ± 0.0003 | 0.0022 | 1 |
| C2 | RS | 1.099 ± 0.001 | 1.10 ± 0.00 | 0.0053 ± 0.0008 | 0.0055 | 1 |
| C3 | NSGA-II | 1.052 ± 0.001 | 1.05 ± 0.00 | 0.0015 ± 0.0002 | 0.0025 | 2 |
| C3 | RS | 1.036 ± 0.006 | 1.03 ± 0.00 | 0.0104 ± 0.0029 | 0.0120 | 1 |

IGD+ referans cephesi bizim tüm koşularımızın birleşiminden hesaplandığı için
makaledeki IGD+ ile mutlak değer olarak değil, sıralama olarak karşılaştırılmalıdır.

## İstatistik (Wilcoxon işaretli sıra + Benjamini-Hochberg, α = 0.05)

- C1 HV NSGA-II vs RS: medyan fark +0.0003, düzeltilmiş p = 0.0097 → anlamlı
- C2 HV NSGA-II vs RS: medyan fark +0.0063, düzeltilmiş p = 0.0000 → anlamlı
- C3 HV NSGA-II vs RS: medyan fark +0.0151, düzeltilmiş p = 0.0000 → anlamlı
