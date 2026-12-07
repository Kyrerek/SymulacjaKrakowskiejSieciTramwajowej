from pathlib import Path
from trainers import StopRoadTrainer

VP_DIR = Path("data/GTFS_KRK_RT_T/vehicle_positions_new")
MODEL_PATH = Path("data/trained_samplers.json")

# Pobieramy wszystkie archiwa .tar.gz (od 2026-10-18 do 2026-10-27)
archives = sorted(VP_DIR.glob("*.tar.gz"))
print(f"Znaleziono {len(archives)} archiwów do treningu.")

trainer = StopRoadTrainer(dist_num=5, min_samples_per_segment=5)

# Trenujemy bezpośrednio z listy archiwów .tar.gz
# (static_path=None jest tu lepsze, bo 18-22.10 miały inny rozkład niż 23-27.10,
# a do samych czasów przejazdu travel_s rozkład statyczny nie jest potrzebny)
stats = trainer.fit_from_raw_rt(vp_source=archives)

trainer.save(MODEL_PATH)
print("Zakończono trening:", stats)