"""Bounded single-owner archive work, never invoked by the actuator pump."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


class ArchiveBackpressure(RuntimeError):pass


class BoundedArchive:
    def __init__(self,capacity=8):
        if type(capacity) is not int or not 1<=capacity<=32:raise ValueError('Bounded archive capacity1..32 required')
        self.capacity=capacity;self.pending=deque();self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='depth-archive')
        self.submitted=0;self.completed=0;self.peak=0;self.closed=False

    def poll(self):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result();self.completed+=1

    def submit(self,function,*args,**kwargs):
        if self.closed:raise RuntimeError('Archive closed')
        self.poll()
        if len(self.pending)>=self.capacity:raise ArchiveBackpressure('Archive queue full; no silent record loss')
        self.pending.append(self.pool.submit(function,*args,**kwargs));self.submitted+=1
        self.peak=max(self.peak,len(self.pending))

    def close(self):
        if self.closed:return
        self.closed=True;self.pool.shutdown(wait=True)
        while self.pending:self.pending.popleft().result();self.completed+=1

    def diagnostics(self):
        return dict(submitted=self.submitted,completed=self.completed,peak_pending=self.peak,
                    capacity=self.capacity,records_silently_dropped=0)
