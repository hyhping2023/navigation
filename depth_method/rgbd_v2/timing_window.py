"""Exact bounded interval quantiles without per-control-cycle array rebuilds."""
from bisect import bisect_left,insort
from collections import deque
import math


class IntervalWindow:
    def __init__(self,limit):
        if limit<1:raise ValueError('Positive window limit required')
        self.limit=limit;self.values=deque();self.ordered=[]

    def append(self,value):
        value=float(value)
        if not math.isfinite(value):raise ValueError('Finite control interval required')
        if len(self.values)==self.limit:
            removed=self.values.popleft();self.ordered.pop(bisect_left(self.ordered,removed))
        self.values.append(value);insort(self.ordered,value)

    def percentile(self,p,scale=1.):
        if not 0<=p<=100:raise ValueError('Percentile outside [0,100]')
        if not self.ordered:return None
        index=(len(self.ordered)-1)*(p/100.);low=math.floor(index);high=math.ceil(index)
        return (self.ordered[low]+(self.ordered[high]-self.ordered[low])*(index-low))*scale
