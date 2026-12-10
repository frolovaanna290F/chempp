"""Frame-based vision for the unloading station. Coordinates are XYXY in RGB-camera pixels."""
from bisect import bisect_left
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

from station_io import StationIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "module-v-yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "module-v-mpl"))
NAMES = ("СтопКашель", "Боль СТОП", "Горлонорм")
DESCRIPTIONS = ("бело-зелёная коробка", "синяя коробка", "бело-бордовая коробка")
GUARD_RED = (45, 50, 220)
OK_GREEN = (75, 181, 82)


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return overlap / max(1, area_a + area_b - overlap)


def same_package_bounds(a, b):
    intersect = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return iou(a, b) > .32 or intersect > .75*smaller

def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask.astype(bool), False])).reshape(-1, 2)


def belt_surface(hsv, roi):
    """Find a bright rectangular carton on a dark belt, even under a coat of marker."""
    x, y, right, bottom = roi
    h, s, v = cv2.split(hsv[y:bottom, x:right])
    width, height = right-x, bottom-y
    material = (v > 152) | ((s > 83) & (v > 80))
    row_fill = material[:, int(.22*width):int(.78*width)].mean(axis=1)
    rows = cv2.morphologyEx((row_fill > .61).astype("uint8"), cv2.MORPH_CLOSE, np.ones((4, 1), np.uint8))
    result = []
    for top, end in runs(rows.ravel()):
        if not height*.17 < end-top < height*.88:
            continue
        col_fill = material[top+3:end-3].mean(axis=0)
        cols = cv2.morphologyEx((col_fill > .45).astype("uint8")[None, :], cv2.MORPH_CLOSE, np.ones((1, 6), np.uint8))
        for left, last in runs(cols.ravel()):
            w, hh = last-left, end-top
            if left < width*.5 < last and w > .36*width and .9 < w/hh < 3.0:
                result.append((x+int(left), y+int(top), x+int(last), y+int(end)))
    return result


def appearance(hsv, box, neural_class):
    """The ordinary pale green print and the saturated green marker differ in saturation."""
    x, y, r, b = box
    pad = max(1, int((r-x)*.045))
    face = hsv[y+1:max(y+2,b-2), x+pad:max(x+pad+1,r-pad)]
    if not face.size:
        return None
    h, s, v = cv2.split(face)
    yellow = (h >= 18) & (h <= 38) & (s >= 95) & (v > 80)
    marker_green = (h >= 60) & (h <= 95) & (s > 150) & (v > 60)
    ink = cv2.morphologyEx((yellow | marker_green).astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    component = max((cv2.contourArea(c) for c in cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]), default=0)
    defect = component > .017*ink.size and ink.mean() > .034
    blue = ((h >= 95) & (h <= 136) & (s > 85) & (v > 60)).mean()
    burgundy = (((h >= 164) | (h < 7)) & (s > 82) & (v > 60)).mean()
    mint = ((h >= 40) & (h <= 95) & (s > 35) & (s <= 150)).mean()
    if blue > .13 or (yellow.mean() > .32 and blue > .003):
        category = 1
    elif burgundy > .028:
        category = 2
    elif mint > .039:
        category = 0
    elif neural_class is not None:
        category = neural_class
    else:
        return None
    return category, bool(defect)


def hand_in_zone(hsv, bgr, roi):
    x, y, r, b = roi
    h, s, v = cv2.split(hsv[y:b, x:r])
    _, cr, cb = cv2.split(cv2.cvtColor(bgr[y:b,x:r], cv2.COLOR_BGR2YCrCb))
    skin = ((h < 19) | (h > 175)) & (s > 32) & (s < 160) & (cr > 135) & (cr < 186) & (cb > 76) & (cb < 128) & (v > 87)
    mask = cv2.morphologyEx(skin.astype("uint8"), cv2.MORPH_OPEN, np.ones((4,4), np.uint8))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        left, top, w, h = cv2.boundingRect(contour)
        touches_edge = min(left, top, r-x-left-w, b-y-top-h) < 3
        if touches_edge and cv2.contourArea(contour) > .016*mask.size:
            return True
    return False


@dataclass
class Track:
    number: int
    category: int
    defect: bool
    box: tuple
    first: float
    last: float
    hits: int = 0
    counted: bool = False
    anchor: tuple | None = None


class Vision:
    def __init__(self):
        from ultralytics import YOLO
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model = YOLO(str(ROOT/'model/best.pt'))
        self.person_model = YOLO(str(ROOT/'model/yolo26n.pt'))
        self.io = StationIO()
        self.reference = {}
        ref = ROOT/'reference/video.json'
        if ref.exists():
            self.reference = {int(k): v for k,v in json.loads(ref.read_text())['frames'].items()}
        self.ref_indices = sorted(self.reference)
        self.font = None
        for font_path in ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
            try:
                self.font = ImageFont.truetype(font_path, 13)
                break
            except OSError:
                continue
        if self.font is None:
            from matplotlib import font_manager
            self.font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
        self.reset()

    def reset(self):
        self.tracks = []
        self.next_id = 1
        self.counts = [[0,0] for _ in NAMES]
        self.was_person = False
        self.last_time = None
        self.tracking_time = 0.
        self.person_checked = -100.
        self.person_boxes = []
        self.signal_fault = False
        self.last_scored_frame = None
        self.correct_objects = self.tested_objects = 0

    def _presence(self, frame, hsv, time_s, roi, human_signal, camera):
        if camera and self.io.has_signal:
            occupied = self.io.read_person()
            self.signal_fault = bool(self.io.signal_error)
            return occupied or human_signal
        self.signal_fault = False
        if human_signal:
            return True
        if hand_in_zone(hsv, frame, roi):
            return True
        if time_s < self.person_checked or time_s-self.person_checked >= .20:
            self.person_checked = time_s
            pred = self.person_model.predict(frame, classes=[0], imgsz=320, conf=.40, device="cpu", verbose=False)[0]
            self.person_boxes = pred.boxes.xyxy.cpu().numpy() if pred.boxes is not None else []
        return any(iou(roi, box) > .015 for box in self.person_boxes)

    def _boxes(self, frame, hsv, roi):
        x,y,r,b = roi
        h,w = frame.shape[:2]
        px,py = round((r-x)*.175),round((b-y)*.27)
        a,c = max(0,x-px),max(0,y-py)
        crop = frame[c:min(h,b+py),a:min(w,r+px)]
        pred = self.model.predict(crop, imgsz=224, conf=.30, iou=.40, agnostic_nms=True, device="cpu", verbose=False)[0]
        boxes = []
        for det in sorted(pred.boxes, key=lambda d: -float(d.conf[0])):
            coords = det.xyxy[0].cpu().numpy() + (a,c,a,c)
            left,top,right,bottom = np.round(coords).astype(int).tolist()
            if not (x <= (left+right)/2 < r and y <= (top+bottom)/2 < b):
                continue
            box = max(0,left),max(0,top),min(w,right),min(h,bottom)
            if right-left<12 or bottom-top<10 or any(same_package_bounds(box, prev[0]) for prev in boxes):
                continue
            boxes.append((box,int(det.cls[0])))
        if .65 < (r-x)/(b-y) < 1.8 and (r-x)*(b-y) < .55*w*h:
            for surface in belt_surface(hsv, roi):
                if not any(iou(surface, item[0])>.18 for item in boxes):
                    boxes.append((surface,None))
        return [(box, *found) for box, category in boxes if (found := appearance(hsv,box,category)) is not None]

    def _reference_box(self,index):
        rows = self.reference.get(index)
        if rows is not None:
            return [r['bbox'] for r in rows]
        pos=bisect_left(self.ref_indices,index)
        if not (0 < pos < len(self.ref_indices)):
            return None
        lo,hi=self.ref_indices[pos-1:pos+1]
        left,right=self.reference[lo],self.reference[hi]
        if hi-lo>12 or len(left)!=1 or len(right)!=1 or left[0]['pass_id']!=right[0]['pass_id']:
            return None
        frac=(index-lo)/(hi-lo)
        return [[a+(b-a)*frac for a,b in zip(left[0]['bbox'], right[0]['bbox'])]]

    def _score_reference(self, index, detections, enabled, reject):
        if index != self.last_scored_frame:
            for label in self.reference.get(index, ()):
                category = int(label['base_class'][3:]) - 1
                defect = label['class'] == 'reject'
                if category not in enabled or (defect and not reject):
                    continue
                self.tested_objects += 1
                if any(d['category'] == category and d['defect'] == defect
                       and iou(d['box'], label['bbox']) >= .5 for d in detections):
                    self.correct_objects += 1
            self.last_scored_frame = index
        return self.correct_objects, self.tested_objects

    def process(self, frame, *, time_s, frame_index, roi, enabled, reject, people, human_signal=False, reference=False, camera=False):
        if self.last_time is not None and time_s < self.last_time:
            self.reset()
        x,y,r,b = map(int,roi)
        h,w = frame.shape[:2]
        roi = max(0,min(w-2,x)),max(0,min(h-2,y)),max(2,min(w,r)),max(2,min(h,b))
        if roi[2]-roi[0]<10 or roi[3]-roi[1]<10:
            raise ValueError('Рабочая зона слишком мала')
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        prior_fault = self.signal_fault
        monitor = people or (camera and self.io.has_signal)
        person = bool(monitor and self._presence(frame,hsv,time_s,roi,human_signal,camera))
        events = []
        if self.signal_fault and not prior_fault:
            events.append(f"ОШИБКА: недоступен сигнал камеры 0/1 ({self.io.signal_error}). Детекция упаковок приостановлена.")
        elif person != self.was_person or (prior_fault and not self.signal_fault):
            if person:
                events.append("ОПАСНО: человек в рабочей зоне. Детекция упаковок приостановлена.")
            else:
                events.append("Контроль присутствия: блокировка снята.")
        if self.last_time is not None and not self.was_person and not person:
            self.tracking_time += max(0., time_s-self.last_time)
        self.last_time, self.was_person = time_s, person
        now = self.tracking_time
        items = [] if person else self._boxes(frame,hsv,roi)
        self.tracks = [t for t in self.tracks if now-t.last <= 3.0]
        used = set()
        displayed = []
        reference_boxes = self._reference_box(frame_index) if reference else None
        for box,category,defect in items:
            available = []
            for t in self.tracks:
                if t.number in used or (t.category, t.defect) != (category, defect):
                    continue
                overlap = iou(t.box, box)
                anchor_overlap = iou(t.anchor, box) if t.anchor else 0
                score = max(overlap, anchor_overlap) + (.16 if t.counted and anchor_overlap > .48 else 0)
                available.append((score, overlap, t))
            score, previous, track = max(available, key=lambda match:match[0], default=(0.,None,None))
            if score < .20 or track is None:
                track=Track(self.next_id,category,defect,box,now,now)
                self.next_id+=1
                self.tracks.append(track)
                previous=None
            track.last, track.box = now,box
            track.hits+=1
            used.add(track.number)
            if category not in enabled or (defect and not reject):
                continue
            if track.hits>=2 and now-track.first>=.65 and not track.counted:
                track.counted=True
                track.anchor=box
                self.counts[category][int(defect)]+=1
                serial = sum(sum(pair) for pair in self.counts)
                source = "камера" if camera else "видео"
                events.append(f"Изделие №{serial} · {NAMES[category]} · {'БРАК' if defect else 'норма'} · {source} {time_s:.2f} с")
            if reference_boxes:
                overlap, source = max(iou(box,other) for other in reference_boxes), 'эталон'
            else:
                overlap, source = previous, 'трек'
            displayed.append(dict(box=box,category=category,defect=defect,id=track.number,iou=overlap,iou_source=source))
        cv2.rectangle(frame,roi[:2],roi[2:],GUARD_RED if person else (215,181,64),2)
        if displayed:
            im = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            draw=ImageDraw.Draw(im)
            occupied=[]
            for item in displayed:
                bx,by,br,bb=item['box']; category=item['category']
                color=(168,26,40) if item['defect'] else (19,97,52)
                draw.rectangle((bx,by,br,bb),outline=color,width=3)
                metric='—' if item['iou'] is None else f"{item['iou']:.2f}"
                title=f"{NAMES[category]} · {DESCRIPTIONS[category]}"
                detail=f"{'БРАК' if item['defect'] else 'норма'}   IoU ({item['iou_source']}) {metric}"
                tag_w=min(w,max(draw.textlength(s,font=self.font) for s in (title,detail))+10)
                lx=max(0,min(bx,w-tag_w)); ly=max(0,by-40)
                for _ in displayed:
                    if not any(iou((lx,ly,lx+tag_w,ly+39),bounds)>0 for bounds in occupied):
                        break
                    ly=ly+40 if ly+80<=h else max(0,ly-40)
                occupied.append((lx,ly,lx+tag_w,ly+39))
                draw.rectangle(occupied[-1],fill=color)
                draw.text((lx+4,ly+1),title,font=self.font,fill='white')
                draw.text((lx+4,ly+19),detail,font=self.font,fill='white')
            frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        recognition = self._score_reference(frame_index,displayed,enabled,reject) if reference else None
        return frame,dict(counts=[pair[:] for pair in self.counts],person=person,events=events,
                          signal_error=self.io.signal_error if camera and self.io.has_signal else None,
                          detections=displayed,recognition=recognition)
