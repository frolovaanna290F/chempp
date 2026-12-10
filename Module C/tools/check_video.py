"""Run the real detector on the demonstration clip and compare it with human labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import Vision, iou


def run(step, report):
    reference = json.loads((ROOT/'reference/video.json').read_text())
    video = ROOT/'sample/video.webm'
    if hashlib.sha256(video.read_bytes()).hexdigest() != reference['sha256']:
        raise ValueError('Видео отличается от размеченного эталона')
    frames = {int(k):v for k,v in reference['frames'].items()}
    checks, events, red_times = [], [], []
    counted = []
    model = Vision()
    previous_counts = [[0, 0] for _ in model.counts]
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    started=time.perf_counter()
    totals=Counter()
    try:
        index=0
        processed=0
        while cap.grab():
            if index % step and index not in frames:
                index+=1
                continue
            ok,frame=cap.retrieve()
            if not ok:
                raise IOError(f'Ошибка декодирования кадра {index}')
            _,state=model.process(frame,time_s=index/reference['fps'],frame_index=index,
                                  roi=(88,132,335,336),enabled={0,1,2},reject=True,people=True,reference=True)
            for category, pair in enumerate(state['counts']):
                for defect, amount in enumerate(pair):
                    for _ in range(amount - previous_counts[category][defect]):
                        counted.append((index, f"box{category+1}", bool(defect)))
            previous_counts=state['counts']
            processed+=1
            index+=1
            if state['person']:
                red_times.append(index-1)
            events.extend((index-1, e) for e in state['events'])
            labels=frames.get(index-1)
            if labels is None: continue
            dets=state['detections']
            if not labels:
                totals['empty_tested']+=1
                totals['empty_with_detection']+=bool(dets)
                continue
            ref=labels[0]
            match=max(dets,key=lambda det:iou(det['box'],ref['bbox']),default=None)
            overlap=iou(match['box'],ref['bbox']) if match else 0
            valid=bool(match and overlap>=.5 and ref['base_class']==f"box{match['category']+1}" and
                       match['defect']==(ref['class']=='reject'))
            checks.append(dict(frame=index-1,pass_id=ref['pass_id'],iou=round(overlap,4),
                               correct=valid,blocked=state['person']))
    finally:
        cap.release()
    if index != reference['total_frames'] or not processed:
        raise ValueError(f"Декодировано {index} из {reference['total_frames']} кадров")
    expected=[[0,0] for _ in model.counts]
    verified=[]
    unexpected=[]
    for frame, category, defect in counted:
        timestamp=frame/reference['fps']
        passage=next((p for p in reference['passes'] if p['start_s']<=timestamp<=p['end_s']), None)
        if (passage and passage['base_class']==category and (passage['class']=='reject')==defect
                and passage['id'] not in verified):
            verified.append(passage['id'])
        else:
            unexpected.append(dict(frame=frame,category=category,defect=defect))
    for package in reference['passes']:
        category=int(package['base_class'][3:])-1
        expected[category][int(package['class']=='reject')]+=1
    summary=dict(video_sha256=reference['sha256'],weights_sha256=hashlib.sha256((ROOT/'model/best.pt').read_bytes()).hexdigest(),
                 frame_stride=step,duration_seconds=round(time.perf_counter()-started,2),counts=state['counts'],
                 frames_read=index,frames_processed=processed,reference_counts=expected,annotated_frames=len(checks),
                 correctly_counted_passes=verified,expected_passes=len(reference['passes']),unexpected_counts=unexpected,
                 correct_frames=sum(row['correct'] for row in checks),
                 mean_iou=round(float(np.mean([row['iou'] for row in checks])),4),
                 detected_passes=sorted({row['pass_id'] for row in checks if row['correct']}),
                 person_frames=len(red_times),**totals,events=events,checks=checks)
    if report: report.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print({k:v for k,v in summary.items() if k not in ('checks','events')},flush=True)
    for frame,event in events:
        if 'Изделие №' in event: print(frame,event)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,default=5,help='Process every Nth frame and every labelled frame.')
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    if args.step<1: p.error('Шаг должен быть положительным')
    result=run(args.step,args.report)
    if (result['counts'] != result['reference_counts'] or result['empty_with_detection']
            or result['unexpected_counts'] or len(result['correctly_counted_passes'])!=result['expected_passes']):
        raise SystemExit("Статистика или детекция на пустой ленте расходится с эталоном")
