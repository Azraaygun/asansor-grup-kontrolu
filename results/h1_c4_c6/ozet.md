# H1 — Yeniden üretim özeti

1 koşu, 10,000 çevrim, makaledeki NSGA-II ayarları ve bütçe (fe = 2000·kat).
Makale değerleri: Vodopija vd. (2022) Tablo 5 (HV) ve Tablo 6 (IGD+), 31 koşu, 100.000 çevrim.

| Konf. | Algoritma | HV (bizim) | HV (makale) | IGD+ (bizim) | IGD+ (makale) | Süre/koşu (s) |
| --- | --- | --- | --- | --- | --- | --- |
| C4 | NSGA-II | 1.160 ± 0.000 | 1.16 ± 0.00 | 0.0000 ± 0.0000 | 0.0059 | 132 |
| C4 | RS | 1.076 ± 0.000 | 1.09 ± 0.01 | 0.0596 ± 0.0000 | 0.0482 | 134 |
| C5 | NSGA-II | 0.957 ± 0.000 | 0.95 ± 0.00 | 0.0000 ± 0.0000 | 0.0090 | 166 |
| C5 | RS | 0.766 ± 0.000 | 0.75 ± 0.02 | 0.1047 ± 0.0000 | 0.1297 | 152 |
| C6 | NSGA-II | 0.786 ± 0.000 | 0.79 ± 0.00 | 0.0000 ± 0.0000 | 0.0094 | 181 |
| C6 | RS | 0.609 ± 0.000 | 0.62 ± 0.02 | 0.1332 ± 0.0000 | 0.1356 | 176 |

IGD+ referans cephesi bizim tüm koşularımızın birleşiminden hesaplandığı için
makaledeki IGD+ ile mutlak değer olarak değil, sıralama olarak karşılaştırılmalıdır.

## İstatistik (Wilcoxon işaretli sıra + Benjamini-Hochberg, α = 0.05)

Test için en az 5 koşu ve 2 algoritma gerekir.
