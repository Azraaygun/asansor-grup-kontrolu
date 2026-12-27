# H2 — Dinamik trafik (C3: 5 kat, 3 asansör, p = 0.1)

Politikalar sabit p altında NSGA-II ile bulundu (HV = 1.051). Her hücre 31 tohumun ortalaması.

| Senaryo | Politika | f1 | f2 | Kısıtı sağlayan koşu (%) | 4'ten fazla atlanan yolcu (%) |
| --- | --- | --- | --- | --- | --- |
| sabit p | bekleme odaklı | 0.0517 | 0.1555 | 100 | 0.000 |
| sabit p | denge (diz) | 0.0576 | 0.1084 | 97 | 0.000 |
| sabit p | durma odaklı | 0.0790 | 0.1017 | 0 | 0.082 |
| sabit p | hep dur (taban) | 0.0746 | 0.2587 | 100 | 0.000 |
| gün, ani | bekleme odaklı | 0.0297 | 0.1167 | 100 | 0.000 |
| gün, ani | denge (diz) | 0.0342 | 0.0779 | 97 | 0.000 |
| gün, ani | durma odaklı | 0.0562 | 0.0652 | 0 | 0.539 |
| gün, ani | hep dur (taban) | 0.0369 | 0.1928 | 100 | 0.000 |
| gün, kademeli | bekleme odaklı | 0.0299 | 0.1172 | 100 | 0.000 |
| gün, kademeli | denge (diz) | 0.0344 | 0.0783 | 97 | 0.000 |
| gün, kademeli | durma odaklı | 0.0566 | 0.0658 | 0 | 0.522 |
| gün, kademeli | hep dur (taban) | 0.0374 | 0.1935 | 100 | 0.000 |
| gün, kademeli + gürültü | bekleme odaklı | 0.0293 | 0.1171 | 100 | 0.000 |
| gün, kademeli + gürültü | denge (diz) | 0.0334 | 0.0777 | 94 | 0.001 |
| gün, kademeli + gürültü | durma odaklı | 0.0555 | 0.0645 | 0 | 0.536 |
| gün, kademeli + gürültü | hep dur (taban) | 0.0368 | 0.1970 | 100 | 0.000 |

## Ani geçişte toparlanma süresi (medyan, çevrim)

| Geçiş | bekleme odaklı | denge (diz) | durma odaklı | hep dur (taban) |
| --- | --- | --- | --- | --- |
| gece → sabah | 150 | 100 | 50 | 450 |
| sabah → öğle | 100 | 100 | 0 | 200 |
| öğle → akşam | 0 | 50 | 0 | 150 |
| akşam → gece | 100 | 150 | 350 | 250 |
| sabah → akşam | 100 | 50 | 0 | 150 |
