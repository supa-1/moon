"""Bounded spatial association to the stopped-on target, independent of raw IDs.

SEARCH_STOP follows one nearby candidate while the body finishes stopping.
PRECISION fixes that spatial anchor. Ambiguity, a long gap, wrong class, or a
large position/size change never authorizes depth confirmation or movement.
"""
import math


def bbox(value):
    if not isinstance(value,(list,tuple)) or len(value)!=4:
        return None
    if not all(type(v) in (int,float) and math.isfinite(v) for v in value):
        return None
    x1,y1,x2,y2=value
    return tuple(value) if x2>x1 and y2>y1 else None


def overlap(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.


class TargetReference:
    def __init__(self,settings):
        self.settings=settings
        self.key=None
        self.anchor=None
        self.last_capture=None
        self.reference_id=None
        self.class_id=None
        self.fixed=False

    def set_reference(self,reference):
        if not isinstance(reference,dict):return False
        region=bbox(reference.get('bbox_xyxy'))
        captured=reference.get('captured_monotonic')
        ref_id=reference.get('target_id')
        frame=reference.get('frame_number')
        if (region is None or type(captured) not in (int,float) or not math.isfinite(captured) or
                type(ref_id) is not int or ref_id<1 or type(frame) is not int or frame<0 or
                type(reference.get('class_id')) is not int):
            return False
        key=(ref_id,frame,captured)
        if key!=self.key:
            self.key=key;self.anchor=region;self.last_capture=captured
            self.reference_id=ref_id;self.class_id=reference['class_id'];self.fixed=False
        return True

    def fix_anchor(self):
        self.fixed=True

    def select(self,detections,shape,captured):
        if self.anchor is None:return None,'reference_invalid'
        if (type(captured) not in (int,float) or not math.isfinite(captured) or
                captured<=self.last_capture):return None,'reference_frame_old'
        if captured-self.last_capture>self.settings['reference_max_gap_s']:
            return None,'reference_gap_expired'
        h,w=shape
        old=self.anchor;ow,oh=old[2]-old[0],old[3]-old[1]
        matches=[]
        for target in detections:
            region=bbox(target.bbox_xyxy)
            if target.class_id!=self.class_id or region is None:continue
            if not all(0<=region[i]<=limit for i,limit in enumerate((w,h,w,h))):continue
            nw,nh=region[2]-region[0],region[3]-region[1]
            ratio=max(nw/ow,ow/nw,nh/oh,oh/nh)
            shift=math.hypot((region[0]+region[2]-old[0]-old[2])/2,
                             (region[1]+region[3]-old[1]-old[3])/2)
            if ratio>self.settings['reference_max_size_ratio']:continue
            if overlap(region,old)>=self.settings['reference_iou_min'] or shift<=w*self.settings['reference_center_fraction']:
                matches.append(target)
        if not matches:return None,'reference_not_found'
        if len(matches)!=1:return None,'reference_ambiguous'
        selected=matches[0]
        self.last_capture=captured
        if not self.fixed:self.anchor=tuple(selected.bbox_xyxy)
        return selected,'reference_matched'
