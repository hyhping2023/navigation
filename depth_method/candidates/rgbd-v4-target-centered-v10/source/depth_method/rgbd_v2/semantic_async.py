"""Asynchronous masks remain attached to their original image and pose."""
from dataclasses import dataclass
import queue
import threading
import time


@dataclass(frozen=True)
class SemanticSource:
    frame: object
    anchor: int
    odom_pose: tuple
    category: str
    task_epoch: str


class AsyncSemantics:
    def __init__(self,detector):
        self.detector=detector;self.inbox=queue.Queue(maxsize=1);self.outbox=queue.Queue(maxsize=2)
        self.stop=threading.Event();self.thread=threading.Thread(target=self._run,daemon=True)
        self.submitted=0;self.dropped=0;self.completed=0;self.thread.start()

    def submit(self,source):
        if self.stop.is_set():return False
        try:self.inbox.put_nowait(source)
        except queue.Full:
            try:self.inbox.get_nowait();self.dropped+=1
            except queue.Empty:pass
            try:self.inbox.put_nowait(source)
            except queue.Full:return False
        self.submitted+=1;return True

    def _run(self):
        while not self.stop.is_set():
            try:source=self.inbox.get(timeout=.05)
            except queue.Empty:continue
            if source is None or self.stop.is_set():return
            began=time.perf_counter()
            try:
                detections=self.detector.detect(source.frame,source.category)
                result=dict(source=source,detections=detections,relevance_scores=dict(getattr(self.detector,'last_relevance_scores',{})),surfaces=list(getattr(self.detector,'last_surfaces',[])),
                            identity_landmarks=list(getattr(self.detector,'last_identity_landmarks',[])),
                            wall_s=time.perf_counter()-began,error=None)
            except Exception as error:result=dict(source=source,error=repr(error))
            self.completed+=1
            try:self.outbox.put_nowait(result)
            except queue.Full:
                try:self.outbox.get_nowait()
                except queue.Empty:pass
                try:self.outbox.put_nowait(result)
                except queue.Full:pass

    def poll(self):
        results=[]
        while True:
            try:results.append(self.outbox.get_nowait())
            except queue.Empty:return results

    def close(self,wait_s=.1):
        self.stop.set()
        # Wake an idle worker immediately; setting an Event alone does not wake
        # Queue.get. Keep the original bounded join for active inference.
        try:self.inbox.put_nowait(None)
        except queue.Full:
            try:self.inbox.get_nowait();self.dropped+=1
            except queue.Empty:pass
            try:self.inbox.put_nowait(None)
            except queue.Full:pass
        self.thread.join(timeout=max(0.,float(wait_s)))
        return not self.thread.is_alive()
