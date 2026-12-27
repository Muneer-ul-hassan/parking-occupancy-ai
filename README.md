# AI Parking Occupancy

Camera-only parking bay occupancy for parking operators, malls and councils. YOLOv8n detects every vehicle in frame, clearly-visible free bays are highlighted gold, and the reel shows a live occupied/free count-up with a scan sweep. No ground sensors to install or maintain.

**Demo result (verified frame-by-frame):** 45 vehicles detected, 28 clearly-visible free bays found, 73 places mapped from one CCTV camera.

## Who it is for
Parking operators, shopping malls and councils who want a live free-bay count from cameras they already have, instead of per-bay ground sensors.

## How it works
1. YOLOv8n full-frame detection (imgsz 1280, conf 0.25) on the CCTV feed, IoU-deduped.
2. Free-bay centres are calibrated per camera and verified against the frame (none placed on a vehicle).
3. Occupied vehicles are boxed red, free bays marked gold, counts animate with a scan sweep.

## Run it
```bash
pip install -r requirements.txt
# download the public-domain sample footage (Supercircuits CCTV) from
# https://commons.wikimedia.org/wiki/File:BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm
# save it as assets/parking_cctv.webm, then:
python3 demo/reel_builder_all_bays.py
```
Output: `output/parking_occupancy_all_bays_reel.mp4` (1080x1920, 13.5s).

## Honest limits
- Free-bay count = clearly-visible free bays in frame; occluded bays behind vehicles are not counted.
- Bay positions are defined per camera; a new camera needs bay calibration.
- This is an occupancy counter, not a payment or enforcement system.

Footage: Wikimedia Commons public domain (Supercircuits CCTV sample).
