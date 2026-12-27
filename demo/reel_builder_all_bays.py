"""AI Parking Occupancy v2: EVERY bay in frame.
45 vehicles boxed (YOLOv8n full-frame, deduped, visually verified numbered frame),
28 clearly-visible free bays gold-marked (manually verified points, none on a car).
Suspense audio hook: ticking + heartbeat pulse + riser + sting under strong VO hook.
Safe zone: all text/graphics x60-900, y240-1500.
"""
import asyncio, json, os, subprocess, sys, wave
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = os.path.expanduser('~/workspace/cv-projects/parking-occupancy')
SRC = f'{ROOT}/assets/parking_cctv.webm'
OUT = f'{ROOT}/output'
os.makedirs(OUT, exist_ok=True)
W, H, FPS, DUR = 1080, 1920, 30, 13.5
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def font(s): return ImageFont.truetype(FONT, s)
def text(d, xy, s, size, fill=(255, 255, 255), anchor='la'):
    d.text(xy, s, font=font(size), fill=fill, anchor=anchor,
           stroke_width=2, stroke_fill=(0, 0, 0))

# ---- frames: full frame, no crop/zoom, segment 254s ----
cap = cv2.VideoCapture(SRC); cap.set(cv2.CAP_PROP_POS_MSEC, 254000)
frames = []
for i in range(int(FPS * DUR)):
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
print('frames', len(frames), frames[0].shape)
assert len(frames) == int(FPS * DUR)

# ---- detect every vehicle on reference frame (6s in), dedupe ----
ref = frames[int(FPS * 6)]
model = YOLO(os.path.expanduser('~/workspace/cv-projects/football-analytics/yolov8n.pt'))
r = model.predict(ref, imgsz=1280, conf=0.25, verbose=False)[0]
boxes = []
for b in r.boxes:
    cls = r.names[int(b.cls)]
    if cls in ('car', 'truck', 'bus', 'motorcycle'):
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        boxes.append([x1, y1, x2, y2, float(b.conf), cls])
boxes = sorted(boxes, key=lambda b: -b[4])
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)
VEHICLES = []
for b in boxes:
    if all(iou(b, k) < 0.55 for k in VEHICLES):
        VEHICLES.append(b)
VEHICLES = sorted(VEHICLES, key=lambda b: (b[1], b[0]))  # scan order top->bottom
print('vehicles', len(VEHICLES))
assert len(VEHICLES) == 45, len(VEHICLES)
json.dump(VEHICLES, open(f'{OUT}/detections_all_bays.json', 'w'), indent=1)

# ---- free bays: manually verified centres (1920x1080 coords), none on a vehicle ----
# Far top row: regular bay grid step 81px, occupied bays at 1576/1657/1738 skipped
FREE = [(x, 310) for x in range(604, 1500, 81)] + [(1819, 310)]          # 13
FREE += [(475, 405), (680, 395), (900, 395), (1290, 395), (1532, 395), (1860, 395)]  # far south row 6
FREE += [(1056, 486), (1334, 486), (1612, 491)]                          # middle upper 3
FREE += [(892, 588), (1580, 588), (1715, 588)]                           # middle lower 3
FREE += [(1507, 864)]                                                    # foreground handicapped bay 1
FREE += [(560, 1055), (1720, 1055)]                                      # bottom row 2
print('free', len(FREE))
assert len(FREE) == 28, len(FREE)
# sanity: no free point inside any vehicle box
for (x, y) in FREE:
    for b in VEHICLES:
        assert not (b[0] <= x <= b[2] and b[1] <= y <= b[3]), (x, y, b)

OCC_N, FREE_N = len(VEHICLES), len(FREE)
TOTAL = OCC_N + FREE_N

# reveal timing: scan sweep 0.6s -> 5.2s top to bottom; item appears when scan passes it
def reveal_time(y1080):
    return 0.4 + 4.4 * (y1080 / 1080.0)

writer = cv2.VideoWriter(f'{OUT}/_silent_all.mp4', cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
cover = None; check_frames = {}
for i, f in enumerate(frames):
    t = i / FPS
    canvas = Image.new('RGB', (W, H), (8, 10, 14)); d = ImageDraw.Draw(canvas, 'RGBA')
    # suspense title
    text(d, (60, 245), 'WAIT...', 66, fill=(255, 60, 60))
    text(d, (60, 320), 'EVERY BAY?', 66)
    # gold chip: question first, answer after scan
    d.rounded_rectangle([60, 405, 900, 478], 18, fill=(255, 190, 40))
    chip = 'CAN ONE CAMERA COUNT THEM ALL?' if t < 5.4 else f'{OCC_N} OCCUPIED  •  {FREE_N} FREE'
    text(d, (480, 441), chip, 36 if t < 5.4 else 42, fill=(10, 10, 10), anchor='mm')
    # footage full frame 840x472 at y500
    foot = cv2.resize(f, (840, 472)); foot = cv2.cvtColor(foot, cv2.COLOR_BGR2RGB)
    sx, sy = 840 / 1920, 472 / 1080; ox, oy = 60, 500
    canvas.paste(Image.fromarray(foot), (ox, oy)); d = ImageDraw.Draw(canvas, 'RGBA')
    d.rectangle([ox, oy, ox + 840, oy + 472], outline=(255, 60, 60), width=3)
    # scan line
    if 0.4 <= t <= 4.8:
        scan_y = oy + int(472 * (t - 0.4) / 4.4)
        d.line([(ox, scan_y), (ox + 840, scan_y)], fill=(255, 190, 40, 220), width=4)
        d.rectangle([ox, max(oy, scan_y - 26), ox + 840, scan_y], fill=(255, 190, 40, 36))
    # occupied boxes pop in scan order
    occ_shown = 0
    for b in VEHICLES:
        cy = (b[1] + b[3]) / 2
        if t >= reveal_time(cy):
            occ_shown += 1
            x1, y1, x2, y2 = b[0]*sx+ox, b[1]*sy+oy, b[2]*sx+ox, b[3]*sy+oy
            d.rectangle([x1, y1, x2, y2], outline=(255, 60, 60), width=3)
    # free bay gold diamonds pulse
    free_shown = 0
    for (x, y) in FREE:
        if t >= reveal_time(y):
            free_shown += 1
            cx, cy = x*sx+ox, y*sy+oy
            r_ = 11 + (3 * np.sin(t * 5) if t > 5.4 else 0)
            d.polygon([(cx, cy-r_), (cx+r_, cy), (cx, cy+r_), (cx-r_, cy)],
                      fill=(255, 190, 40, 200), outline=(255, 220, 120), width=2)
    # dashboard count-up
    d.rounded_rectangle([60, 1000, 900, 1490], 22, fill=(18, 24, 34), outline=(255, 60, 60), width=3)
    text(d, (90, 1035), f'VEHICLES DETECTED   {occ_shown}', 44, fill=(255, 90, 90))
    text(d, (90, 1120), f'FREE BAYS FOUND   {free_shown}', 44, fill=(255, 190, 40))
    text(d, (90, 1205), f'PLACES MAPPED   {occ_shown + free_shown} / {TOTAL}', 44)
    d.rounded_rectangle([90, 1295, 870, 1335], 12, fill=(50, 58, 70))
    if TOTAL:
        d.rounded_rectangle([90, 1295, 90 + 780 * (occ_shown + free_shown) / TOTAL, 1335], 12, fill=(255, 190, 40))
    text(d, (90, 1365), 'No ground sensors. Just one camera.', 36, fill=(200, 210, 220))
    text(d, (90, 1420), 'For parking operators + malls', 34, fill=(200, 210, 220))
    text(d, (90, 1452), 'Muneer Ul Hassan', 26, fill=(160, 170, 180))
    if i == int(FPS * 8): cover = canvas.copy()
    for sec in (1, 4, 8, 12):
        if i == int(FPS * sec): check_frames[sec] = canvas.copy()
    writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
writer.release()
if cover: cover.save(f'{OUT}/parking_occupancy_all_bays_cover.jpg', quality=92)
# check tile + safe-zone overlay proof
tile = Image.new('RGB', (1080, 480), (0, 0, 0))
for j, sec in enumerate((1, 4, 8, 12)):
    tile.paste(check_frames[sec].resize((270, 480)), (j * 270, 0))
tile.save(f'{OUT}/check_tile_all_bays.jpg', quality=90)
sz = check_frames[8].copy(); d = ImageDraw.Draw(sz)
d.rectangle([60, 240, 900, 1500], outline=(0, 255, 0), width=6)
sz.save(f'{OUT}/safezone_check_all_bays.jpg', quality=90)

# ---- suspense voiceover hook, no DM ----
VO = ("Wait! Can one camera count every bay here? Watch closely. "
      "Forty-five vehicles detected, twenty-eight free bays found. "
      "No ground sensors. Just one camera.")
async def tts():
    import edge_tts, ssl, edge_tts.communicate as ec
    ec.SSL_CTX = ssl.create_default_context(cafile=os.environ.get('SSL_CERT_FILE'))
    await edge_tts.Communicate(VO, 'en-US-GuyNeural', rate='+18%', pitch='-8Hz',
        proxy=os.environ.get('https_proxy') or os.environ.get('HTTPS_PROXY')).save(f'{OUT}/_vo_all.mp3')
asyncio.run(tts())

# ---- suspense bed: heartbeat pulse + ticking + riser + sting + gentle pad ----
sr = 44100; tt = np.arange(int(sr * DUR)) / sr
bed = np.zeros_like(tt)
# heartbeat low pulse, faster during scan
for start in np.arange(0.2, 5.4, 0.75):
    env = np.exp(-((tt - start) ** 2) / 0.004) * (tt >= start)
    bed += 0.55 * np.sin(2 * np.pi * 55 * tt) * env
    env2 = np.exp(-((tt - start - 0.18) ** 2) / 0.003) * (tt >= start + 0.18)
    bed += 0.35 * np.sin(2 * np.pi * 49 * tt) * env2
# ticking clock 0.6-5.2s
for start in np.arange(0.6, 5.2, 0.25):
    env = np.exp(-((tt - start) ** 2) / 0.00012) * (tt >= start)
    bed += 0.20 * np.sin(2 * np.pi * 1800 * tt) * env
# riser 4.2-5.4s
riser_mask = (tt >= 4.2) & (tt <= 5.4)
freq = 220 + 660 * (tt - 4.2) / 1.2
phase = 2 * np.pi * np.cumsum(freq) / sr
bed += np.where(riser_mask, 0.10 * np.sin(phase) * (tt - 4.2) / 1.2, 0)
# sting chord at reveal 5.4s
env = np.exp(-np.maximum(tt - 5.4, 0) * 1.8) * (tt >= 5.4)
for fq in (261.6, 329.6, 392.0, 523.3):
    bed += 0.14 * np.sin(2 * np.pi * fq * tt) * env
# gentle polite pad after reveal
pad_mask = tt >= 5.4
for fq in (261.6, 329.6, 392.0):
    bed += np.where(pad_mask, 0.045 * np.sin(2 * np.pi * fq * tt) *
                    (0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * tt)), 0)
bed = np.clip(bed, -0.95, 0.95)
with wave.open(f'{OUT}/_suspense.wav', 'w') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((bed * 32767).astype(np.int16).tobytes())

subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f'{OUT}/_silent_all.mp4',
                '-i', f'{OUT}/_vo_all.mp3', '-i', f'{OUT}/_suspense.wav',
                '-filter_complex',
                '[1:a]adelay=300|300,volume=1.05[vo];[2:a]volume=0.55[m];'
                '[vo][m]amix=inputs=2:duration=first:dropout_transition=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]',
                '-map', '0:v', '-map', '[a]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-r', '30', '-b:v', '8M', '-c:a', 'aac', '-t', str(DUR),
                f'{OUT}/parking_occupancy_all_bays_reel.mp4'], check=True)
print('done', OCC_N, FREE_N, TOTAL)
