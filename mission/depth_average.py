"""Read the exact bbox-center pixel and average a bounded batch of depths.

No tracking IDs or historic boxes are used. Invalid values are excluded first;
median/MAD rejects frame outliers; the final result is an arithmetic mean.
"""
from collections import deque
import math
import statistics


def center_depth(depth_mm,box,settings,source_shape=None):
    if depth_mm is None or depth_mm.ndim!=2:return None,None,'center_depth_shape_invalid'
    if not isinstance(box,(tuple,list)) or len(box)!=4:return None,None,'center_box_invalid'
    if not all(type(v) in (int,float) and math.isfinite(v) for v in box):return None,None,'center_box_invalid'
    x1,y1,x2,y2=box
    if x2<=x1 or y2<=y1:return None,None,'center_box_invalid'
    cx,cy=(x1+x2)/2,(y1+y2)/2
    if source_shape is not None:
        sh,sw=source_shape[:2]
        dh,dw=depth_mm.shape
        # Both streams use the same uncropped 16:9 camera field and EEPROM K.
        # Scale coordinates only; never interpolate depth or shrink RGB pixels.
        if sh<=0 or sw<=0 or sh*dw!=sw*dh:
            return None,None,'center_geometry_mismatch'
        if not (0<=cx<sw and 0<=cy<sh):return None,None,'center_outside_image'
        x=min(dw-1,int(round(cx*dw/sw)))
        y=min(dh-1,int(round(cy*dh/sh)))
    else:
        x,y=int(round(cx)),int(round(cy))
    if not (0<=x<depth_mm.shape[1] and 0<=y<depth_mm.shape[0]):return None,None,'center_outside_image'
    raw=float(depth_mm[y,x])
    value=raw/1000.
    if not math.isfinite(value):return None,(x,y),'center_depth_invalid'
    if not settings['depth_min_m']<=value<=settings['depth_max_m']:
        return value,(x,y),'center_depth_invalid'
    return value,(x,y),'center_depth_valid'


class DepthAverage:
    def __init__(self,settings):
        self.settings=settings
        self.samples=deque(maxlen=settings['depth_batch_size'])
        self.last_sequence=-1
        self.last_capture=float('-inf')

    def clear(self):
        self.samples.clear();self.last_sequence=-1;self.last_capture=float('-inf')

    def expire(self,now):
        while self.samples and now-self.samples[0][1]>self.settings['depth_batch_window_s']:
            self.samples.popleft()

    def add(self,value,captured,sequence,now):
        self.expire(now)
        if (type(sequence) is not int or sequence<=self.last_sequence or
                type(captured) not in (int,float) or not math.isfinite(captured) or captured<=self.last_capture or
                not 0<=now-captured<=self.settings['max_measurement_age_s']):
            return False
        valid=(type(value) in (int,float) and math.isfinite(value) and
               self.settings['depth_min_m']<=value<=self.settings['depth_max_m'])
        self.samples.append((float(value) if valid else None,captured,sequence))
        self.last_sequence=sequence;self.last_capture=captured
        return True

    def summary(self,now):
        self.expire(now)
        good=[s for s in self.samples if s[0] is not None]
        result=dict(sample_count=len(self.samples),invalid_count=len(self.samples)-len(good),
                    valid_count=len(good),outlier_count=0,inlier_count=0,mean_m=None,
                    preview_mean_m=None,preview_inlier_count=0,preview_outlier_count=0,
                    preview_spread_m=None,
                    captured_monotonic=None,frame_number=None,span_s=None,current_inlier=False,reason='depth_batch_collecting')
        # Display-only running estimate. It never sets mean_m/valid/stable or
        # substitutes for the complete batch required by the motion planner.
        if good:
            preview_median=statistics.median(s[0] for s in good)
            preview_mad=statistics.median(abs(s[0]-preview_median) for s in good)
            preview_tolerance=max(self.settings['depth_batch_outlier_floor_m'],self.settings['depth_batch_mad_scale']*preview_mad)
            preview_kept=[s[0] for s in good if abs(s[0]-preview_median)<=preview_tolerance]
            result.update(preview_mean_m=math.fsum(preview_kept)/len(preview_kept),
                          preview_inlier_count=len(preview_kept),preview_outlier_count=len(good)-len(preview_kept),
                          preview_spread_m=max(preview_kept)-min(preview_kept))
        if len(self.samples)<self.settings['depth_batch_size']:return result
        if len(good)<self.settings['depth_batch_min_valid']:
            result['reason']='depth_batch_invalid';return result
        median=statistics.median(s[0] for s in good)
        mad=statistics.median(abs(s[0]-median) for s in good)
        tolerance=max(self.settings['depth_batch_outlier_floor_m'],self.settings['depth_batch_mad_scale']*mad)
        kept=[s for s in good if abs(s[0]-median)<=tolerance]
        result.update(inlier_count=len(kept),outlier_count=len(good)-len(kept))
        if len(kept)<self.settings['depth_batch_min_valid']:
            result['reason']='depth_batch_outliers';return result
        if max(s[0] for s in kept)-min(s[0] for s in kept)>self.settings['depth_batch_max_spread_m']:
            result['reason']='depth_batch_mixed';return result
        oldest=min(s[1] for s in kept);latest=max(kept,key=lambda s:s[1])
        result.update(mean_m=math.fsum(s[0] for s in kept)/len(kept),
                      captured_monotonic=latest[1],frame_number=latest[2],span_s=latest[1]-oldest,
                      current_inlier=self.samples[-1] in kept)
        result['reason']='depth_mean_ready' if 0<=now-latest[1]<=self.settings['max_measurement_age_s'] else 'depth_mean_stale'
        return result
