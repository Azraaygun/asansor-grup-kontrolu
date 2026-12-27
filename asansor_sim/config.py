"""Bina ve asansör parametreleri."""
from dataclasses import dataclass


@dataclass
class BuildingConfig:
    n_floors: int = 12            # kat sayısı (0 = zemin/lobi)
    n_cars: int = 4               # asansör sayısı
    capacity: int = 13            # kabin kapasitesi (kişi)
    floor_time: float = 2.0       # bir kat arası seyir süresi (s)
    door_open_time: float = 2.0   # kapı açılma (s)
    door_close_time: float = 3.0  # kapı kapanma (s)
    board_time: float = 1.0       # kişi başı inme/binme (s)
    dt: float = 0.5               # simülasyon zaman adımı (s)

    # Basit enerji modeli (yaklaşık, karşılaştırma amaçlı):
    # kat başına enerji = e_floor_base + e_floor_load * |yük - %50 kapasite| / kapasite
    # (karşı ağırlık genelde %40-50 yüke göre dengelenir; dengeden sapma enerji harcatır)
    e_floor_base: float = 8.0     # kJ / kat
    e_floor_load: float = 30.0    # kJ / kat, tam dengesizlikte ek
    e_stop: float = 6.0           # kJ / duruş (hızlanma-yavaşlama)

    def __post_init__(self):
        if self.n_floors < 2:
            raise ValueError("En az 2 kat gerekli")
        if self.n_cars < 1:
            raise ValueError("En az 1 asansör gerekli")
        if self.capacity < 1:
            raise ValueError("Kapasite en az 1 olmalı")
