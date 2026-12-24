"""Convert stable observations into a reviewable timeline."""
from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from vision import Video, checker, detect, read_position

def coord(idx):
    return chr(97+idx%8) + str(8-idx//8)


@dataclass
class Event:
    time: float
    position: tuple
    origin: int | None = None
    target: int | None = None
    removed: tuple = ()
    changed: tuple = ()
    kind: str = 'initial'
    color: int | None = None
    inferred_order: bool = False

    @property
    def notation(self):
        if self.origin is None:
            return ''
        return coord(self.origin) + (':' if self.removed else '-') + coord(self.target)


def diff(old, new, t):
    changed = tuple(i for i, (a, b) in enumerate(zip(old, new)) if a != b)
    for color in (-1, 1):
        a = [i for i in changed if old[i] == color and new[i] == 0]
        b = [i for i in changed if old[i] == 0 and new[i] == color]
        captured = tuple(i for i in changed if old[i] == -color and new[i] == 0)
        if len(a) != 1 or len(b) != 1 or len(changed) != len(captured)+2:
            continue
        r0, c0 = divmod(a[0], 8)
        r1, c1 = divmod(b[0], 8)
        if not captured and abs(r1-r0) != abs(c1-c0):
            continue
        if len(captured) == 1:
            rr, cc = divmod(captured[0], 8)
            between = (min(r0,r1) < rr < max(r0,r1) and min(c0,c1) < cc < max(c0,c1)
                       and abs(rr-r0) == abs(cc-c0) and abs(rr-r1) == abs(cc-c1))
            if not between:
                continue
        return Event(t, new, a[0], b[0], captured, changed, 'move', color)
    return Event(t, new, changed=changed, kind='review')



def projected_move(before, origin, target, color):
    """Apply one diagonal move with at most one capture; not a full rule engine."""
    if before[origin] != color or before[target] != 0:
        return None
    r, c = divmod(origin, 8)
    rr, cc = divmod(target, 8)
    n = abs(rr-r)
    if n == 0 or n != abs(cc-c):
        return None
    dr, dc = (rr-r)//n, (cc-c)//n
    between = [(r+i*dr)*8+c+i*dc for i in range(1,n)]
    occupied = [i for i in between if before[i]]
    if len(occupied) > 1 or any(before[i] == color for i in occupied):
        return None
    after = list(before)
    after[origin], after[target] = 0, color
    for i in occupied:
        after[i] = 0
    return tuple(after)


def split_two(before, after, t, previous_color):
    """Infer intermediate state only if exactly one ordered pair fits the observation."""
    if previous_color not in (-1, 1):
        return ()
    color = -previous_color
    candidates = []
    destinations = [i for i in range(64) if after[i] == color and before[i] != color]
    if len(destinations) != 1:
        return ()
    for origin in range(64):
        if before[origin] != color or after[origin] == color:
            continue
        middle = projected_move(before, origin, destinations[0], color)
        if middle is None:
            continue
        second = diff(middle, after, t)
        if second.color != -color:
            continue
        if projected_move(middle, second.origin, second.target, -color) != after:
            continue
        first = diff(before, middle, t)
        if first.color != color:
            continue
        first.inferred_order = second.inferred_order = True
        candidates.append((first, second))
    return candidates[0] if len(candidates) == 1 else ()


class Stabilizer:
    def __init__(self, frames=4):
        self.frames = frames
        self.last = None
        self.candidate = None
        self.count = 0

    def push(self, t, position):
        if position is None:
            self.candidate = None
            self.count = 0
            return None
        if position != self.candidate:
            self.candidate = position
            self.count = 1
        else:
            self.count += 1
        # The timestamp points at the confirmed, clean video frame.
        if self.count != self.frames or position == self.last:
            return None
        event = Event(t, position) if self.last is None else diff(self.last, position, t)
        self.last = position
        return event


def find_in_video(path, start, lookahead=12, cancelled=lambda:False):
    with Video(path) as v:
        t = start
        while t < min(v.duration, start+lookahead) and not cancelled():
            f = v.frame(t)
            q = detect(f)
            if q is not None:
                return t, q
            t += 1
    return None


def analyse(path, start, end, board, on_progress=lambda *x: None, cancelled=lambda:False, rate=5):
    events = []
    skipped = 0
    previous_color = None
    recent_gray = deque(maxlen=max(1, round(rate/5)))
    smooth = Stabilizer(frames=4)
    with Video(path) as stream:
        end = min(end, stream.duration)
        for k, (t, frame) in enumerate(stream.samples(start, end, rate)):
            if cancelled():
                break
            image = board.warp(frame)
            score, parity = checker(image)
            # Ignore a shaky/obstructed frame rather than recording its disturbance.
            gray = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (80, 80))
            # Compare over roughly 0.2 s, even when sampling twice as often.
            motion = float(np.mean(cv.absdiff(gray, recent_gray[0]))) if recent_gray else 0
            recent_gray.append(gray)
            position = read_position(image, board.parity)
            credible = (score >= max(9, board.score * .32) and parity == board.parity
                        and motion < 9 and 0 < sum(x != 0 for x in position) <= 24
                        and position.count(1) <= 12 and position.count(-1) <= 12)
            if not credible:
                skipped += 1
            previous_position = smooth.last
            event = smooth.push(t, position if credible else None)
            if event is not None:
                pair = split_two(previous_position, position, t, previous_color) if event.kind == 'review' else ()
                if pair:
                    events.extend(pair)
                    previous_color = pair[-1].color
                else:
                    events.append(event)
                    previous_color = event.color
            if k % 5 == 0:
                on_progress(t, len(events))
    return events, skipped
