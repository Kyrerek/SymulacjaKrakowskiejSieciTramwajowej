from pathlib import Path
import re

from trainers import StopRoadTrainer
import pandas as pd
import realtime_data as rt_proc

VP_DIR = Path("data/GTFS_KRK_RT_T/vehicle_positions_new")
SNAPSHOT_DIR = Path("data/GTFS_KRK_RT_T/old_static_gtfs_new")
MODEL_PATH = Path("data/trained_samplers.json")

archives = sorted(VP_DIR.glob("*.tar.gz"))
trainer = StopRoadTrainer(dist_num=5, min_samples_per_segment=5)

all_segments = []

for archive in archives:
    # Nazwa archiwum, np. 2026-10-18.tar.gz
    day = archive.name.removesuffix(".tar.gz")

    vp = rt_proc.parse_vehicle_positions(archive)
    static_path = rt_proc.pick_static_snapshot(day, SNAPSHOT_DIR)
    static = rt_proc.load_static(static_path)

    events = rt_proc.build_stop_events(vp, static)
    segments = rt_proc.build_segment_observations(events)
    all_segments.append(segments)

combined = pd.concat(all_segments, ignore_index=True)
stats = trainer.fit_from_observations(combined)
trainer.save(MODEL_PATH)

print("Zakończono trening:", stats)