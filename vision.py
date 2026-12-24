"""Board geometry, pixel-based piece classification, and video input."""
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

SIZE = 400
CELL = SIZE // 8
GRID = (np.indices((8, 8)).sum(axis=0) % 2).astype(bool)

@dataclass
class Board:
    corners: np.ndarray
    parity: int
    score: float

    def warp(self, frame):
        target = np.float32([[0, 0], [SIZE-1, 0], [SIZE-1, SIZE-1], [0, SIZE-1]])
        matrix = cv.getPerspectiveTransform(np.float32(self.corners), target)
        return cv.warpPerspective(frame, matrix, (SIZE, SIZE))


def ordered(quad):
    """Clockwise order starting at the upper-left corner."""
    points = np.float32(quad).reshape(4, 2)
    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    points = points[np.argsort(angles)]
    return np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)


def corner_levels(warp):
    gray = cv.cvtColor(warp, cv.COLOR_BGR2GRAY).astype(np.float32)
    cells = gray.reshape(8, CELL, 8, CELL).transpose(0, 2, 1, 3)
    # Samples close to cell corners, away from typical piece centres.
    b = np.concatenate([cells[:, :, y:y+5, x:x+5].reshape(8, 8, 25)
                        for y in (8, 37) for x in (8, 37)], axis=2)
    return cells, np.median(b, axis=2)


def checker(warp):
    _, b = corner_levels(warp)
    a0, a1 = b[~GRID], b[GRID]
    parity = int(np.median(a1) < np.median(a0))
    x = (b[:, 1:] - b[:, :-1]) * np.where(GRID[:, 1:] == parity, -1, 1)
    y = (b[1:, :] - b[:-1, :]) * np.where(GRID[1:, :] == parity, -1, 1)
    signed = np.r_[x.ravel(), y.ravel()]
    # The median tests contrast; the agreement term rejects random textures.
    return float(np.median(signed) * np.mean(signed > 7)), parity


def line_candidates(gray, edge):
    """Grid hypotheses when an angled board has no closed outer contour."""
    h, w = gray.shape
    found = cv.HoughLinesP(edge, 1, np.pi / 180, 34, minLineLength=int(w*.12), maxLineGap=16)
    if found is None:
        return
    horizontal, vertical = [], []
    def add(group, line, position, length):
        if all(abs(position-y) > 5 for y, _ in group):
            group.append((position, line))
    for x1,y1,x2,y2 in sorted(found.reshape(-1,4), key=lambda k: -np.hypot(k[2]-k[0], k[3]-k[1])):
        dx,dy = float(x2-x1),float(y2-y1)
        n = float(np.hypot(dx, dy))
        if not n:
            continue
        a,b = -dy/n, dx/n
        c = -(a*x1+b*y1)
        if abs(dy) < .24*abs(dx) and len(horizontal) < 14:
            add(horizontal, (a,b,c), -(a*w*.5+c)/b, n)
        if abs(dx) < .58*abs(dy) and len(vertical) < 16:
            add(vertical, (a,b,c), -(b*h*.6+c)/a, n)
    horizontal.sort()
    vertical.sort()
    def intersect(j,k):
        a,b,c = j
        d,e,f = k
        de = a*e-b*d
        return ((b*f-c*e)/de, (c*d-a*f)/de)
    grid = np.float32([(x+dx,y+dy) for y in range(8) for x in range(8)
                        for dy in (.21,.79) for dx in (.21,.79)]).reshape(1,-1,2)
    src = np.float32([[0,0],[8,0],[8,8],[0,8]])
    candidates = []
    for nt,(yt,top) in enumerate(horizontal):
        for yb,bottom in horizontal[nt+1:]:
            if yb-yt < h*.22:
                continue
            for nl,(xl,left) in enumerate(vertical):
                for xr,right in vertical[nl+1:]:
                    if not w*.19 < xr-xl < w*.86:
                        continue
                    p = np.float32([intersect(top,left),intersect(top,right),
                                     intersect(bottom,right),intersect(bottom,left)])
                    if (np.any(p < [-3,-3]) or np.any(p > [w+2,h+2]) or
                        not cv.isContourConvex(p) or cv.contourArea(p) < h*w*.06):
                        continue
                    # Cheap checker metric: read only four points per cell.
                    mat = cv.getPerspectiveTransform(src,p)
                    xy = np.rint(cv.perspectiveTransform(grid,mat)[0]).astype(int)
                    x,y = np.clip(xy[:,0],0,w-1),np.clip(xy[:,1],0,h-1)
                    b = np.median(gray[y,x].reshape(8,8,4),axis=2)
                    delta = abs(float(np.median(b[GRID]))-float(np.median(b[~GRID])))
                    agree = np.mean((b[GRID] > np.median(b)) == (np.median(b[GRID])>np.median(b[~GRID])))
                    if delta >= 16 and agree > .65:
                        candidates.append((delta*agree,p))
    for _, q in sorted(candidates,key=lambda it:-it[0])[:16]:
        yield q


def grid_quality(warp):
    """Also check the agreement in each grid direction."""
    _, b = corner_levels(warp)
    parity = int(np.median(b[GRID]) < np.median(b[~GRID]))
    x = (b[:, 1:] - b[:, :-1]) * np.where(GRID[:, 1:] == parity, -1, 1)
    y = (b[1:, :] - b[:-1, :]) * np.where(GRID[1:, :] == parity, -1, 1)
    agree = min(np.mean(x > 7), np.mean(y > 7))
    return float(agree)


def edge_alignment(warp, parity):
    """Measure contrast immediately across the seven inner grid lines."""
    gray = cv.cvtColor(warp, cv.COLOR_BGR2GRAY).astype(np.float32)
    centres = np.arange(8)*CELL + CELL//2
    boundaries = np.arange(1, 8)*CELL
    # Sample outside the usual centre of pieces on either side of every line.
    rows = (centres[:, None] + [-15, 15]).ravel()
    dx = gray[rows[:, None], boundaries+4] - gray[rows[:, None], boundaries-4]
    dy = gray[boundaries[:, None]+4, rows] - gray[boundaries[:, None]-4, rows]
    sign_x = np.where(GRID[:, 1:] == parity, -1, 1)
    sign_y = np.where(GRID[1:, :] == parity, -1, 1)
    signed = np.r_[(dx * np.repeat(sign_x, 2, axis=0)).ravel(),
                   (dy * np.repeat(sign_y, 2, axis=1)).ravel()]
    return max(0.0, float(np.median(signed)))


def refine_board(frame, corners):
    """Move one vertex at a time to maximize the checker score."""
    h, w = frame.shape[:2]
    best = Board(corners.copy(), 0, 0)
    best.score, best.parity = checker(best.warp(frame))
    best_value = best.score + .5*edge_alignment(best.warp(frame), best.parity)
    for step in (6, 3, 1):
        for i in range(4):
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                points = best.corners.copy()
                points[i] += (dx, dy)
                if (np.any(points < 0) or np.any(points > [w-1, h-1])
                        or not cv.isContourConvex(points)):
                    continue
                trial = Board(points, 0, 0)
                trial.score, trial.parity = checker(trial.warp(frame))
                value = trial.score + .5*edge_alignment(trial.warp(frame), trial.parity)
                if value > best_value:
                    best, best_value = trial, value
    return best


def detect_full(frame):
    h, w = frame.shape[:2]
    f = min(1.0, 480.0 / w)
    small = cv.resize(frame, None, fx=f, fy=f, interpolation=cv.INTER_AREA)
    h2, w2 = small.shape[:2]
    hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV)
    g = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

    # Local contrast enhancement for finding boundaries in uneven lighting.
    norm = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    warm = cv.inRange(hsv, (4, 35, 72), (45, 255, 255))
    edges = cv.Canny(g, 45, 125)
    local_edges = cv.Canny(norm, 35, 100)
    local = cv.adaptiveThreshold(norm, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv.THRESH_BINARY_INV, 31, 9)
    masks = [cv.morphologyEx(warm, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))]
    for source in (edges, local_edges, local):
        for k in (3, 7, 13):
            masks.append(cv.morphologyEx(source, cv.MORPH_CLOSE,
                                         np.ones((k, k), np.uint8)))

    selected = []
    def evaluate(points):
        board = Board(points, 0, 0)
        board.score, board.parity = checker(board.warp(small))
        if board.score >= 12:
            selected.append(board)

    for mask in masks:
        contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours, key=cv.contourArea, reverse=True)[:34]:
            x, y, cw, ch = cv.boundingRect(c)
            if cv.contourArea(c) < h2*w2*.05 or not (.3 < cw/ch < 4):
                continue
            candidates = [np.float32([[x, y], [x+cw-1, y],
                                       [x+cw-1, y+ch-1], [x, y+ch-1]])]
            hull = cv.convexHull(c)
            per = cv.arcLength(hull, True)
            for e in (.015, .027, .045, .065):
                q = cv.approxPolyDP(hull, e*per, True)
                if len(q) == 4:
                    candidates.append(ordered(q))
            for p in candidates:
                centre = p.mean(0)
                for factor in (.9, .94, .975, 1.0, 1.025, 1.055, 1.09):
                    points = np.clip(centre+(p-centre)*factor,
                                     [0, 0], [w2-1, h2-1]).astype(np.float32)
                    evaluate(points)

    if max((b.score for b in selected), default=0) < 55:
        for gray, edge in ((g, edges), (norm, local_edges)):
            for p in line_candidates(gray, edge):
                evaluate(p)

    # Rank by contrast and projected area: prefer a nearer, larger valid board.
    def rank(board):
        area = cv.contourArea(board.corners) / (h2*w2)
        return board.score * area**.45

    seeds = []
    for option in sorted(selected, key=rank, reverse=True):
        if not any(np.mean(np.linalg.norm(option.corners-s.corners, axis=1)) < 10
                   for s in seeds):
            seeds.append(option)
        if len(seeds) >= 8:
            break

    refined = []
    for seed in seeds:
        board = refine_board(small, seed.corners)
        if board.score >= 18 and grid_quality(board.warp(small)) >= .73:
            refined.append(board)
    if not refined:
        return None
    best = max(refined, key=lambda b: (b.score + .5*edge_alignment(b.warp(small), b.parity))
               * (cv.contourArea(b.corners)/(h2*w2))**.35)
    return Board(best.corners/f, best.parity, best.score)


def detect(frame):
    """Search the whole image first; retry on the nearer central area if needed."""
    board = detect_full(frame)
    if board is not None:
        return board

    h, w = frame.shape[:2]
    # Cropping removes distant boards and background clutter, and uses more
    # pixels for the foreground grid when its border blends with the table.
    for left, top, right, bottom in ((.10, .25, .90, .98),
                                      (.18, .30, .82, .98)):
        x1, y1 = round(left*w), round(top*h)
        x2, y2 = round(right*w), round(bottom*h)
        crop = frame[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 80:
            continue
        candidate = detect_full(crop)
        if candidate is None or candidate.score < 32:
            continue
        ch, cw = crop.shape[:2]
        q = candidate.corners
        # Reject candidates cut off by artificial crop boundaries.
        if (np.any(q < 3) or np.any(q > [cw-4, ch-4])
                or grid_quality(candidate.warp(crop)) < .78):
            continue
        candidate.corners = q + np.float32([x1, y1])
        return candidate
    return None



def manual(frame, points):
    q = np.float32(points)
    if q.shape != (4, 2) or not cv.isContourConvex(q) or cv.contourArea(q) < 400:
        raise ValueError("Choose four board corners clockwise.")
    board = Board(q, 0, 0)
    board.score, board.parity = checker(board.warp(frame))
    return board


def read_position(warp, parity):
    cells, bg = corner_levels(warp)
    yy, xx = np.ogrid[:CELL, :CELL]
    disc = (yy-24.5)**2 + (xx-24.5)**2 <= 15**2
    levels = cells[:, :, disc]
    delta = levels-bg[..., None]
    central_upper = cells[:, :, (yy-20)**2+(xx-24.5)**2 <= 16**2]
    dark = (np.mean(delta < -26, axis=2) > .58) & (np.median(levels, axis=2) < 126)
    light = ((np.mean(central_upper-bg[..., None] > 28, axis=2) > .40)
             & (np.percentile(central_upper, 80, axis=2) > 152))

    # From a low angle, a piece has a top face and a darker lower rim.
    # A piece can therefore be detectable even if its face matches the square.
    top = cells[:, :, (yy-12)**2+(xx-24.5)**2 < 12**2]
    bottom = cells[:, :, (yy-32)**2+(xx-24.5)**2 < 12**2]
    top_bright = np.percentile(top, 80, axis=2)
    bottom_dark = np.percentile(bottom, 20, axis=2)
    texture = np.percentile(levels, 95, axis=2)-np.percentile(levels, 5, axis=2)
    dark_extra = ((top_bright < 155) & (bg-bottom_dark > 20)
                  & (texture > 35) & (np.median(bottom, axis=2) < bg-12))

    # A bright top and shaded rim support a light piece in glare. Require
    # the shaded rim to be local, not a row-wide change caused by glare.
    left = np.median(cells[:, :, 24:42, :8], axis=(2, 3))
    right = np.median(cells[:, :, 24:42, 42:], axis=(2, 3))
    localized = np.minimum(left, right)-bottom_dark > 14
    light_extra = ((top_bright > 155) & (top_bright-bottom_dark > 42)
                   & (texture > 32) & ((top_bright > bg+8) | (bg >= 175))
                   & (bottom_dark > 45) & localized)

    result = np.zeros((8, 8), np.int8)
    playable = GRID == parity
    result[playable & (dark | dark_extra)] = -1
    result[playable & (light | light_extra)] = 1
    return tuple(int(x) for x in result.flat)


class Video:
    def __init__(self, path):
        self.path = str(Path(path))
        self.cap = cv.VideoCapture(self.path)
        self.fps = self.cap.get(cv.CAP_PROP_FPS)
        self.count = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not self.cap.isOpened() or self.fps <= 0 or self.count < 1:
            self.cap.release()
            raise ValueError("Cannot open this video.")
        self.duration = self.count / self.fps

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cap.release()

    def frame(self, seconds):
        self.cap.set(cv.CAP_PROP_POS_FRAMES, min(self.count-1, max(0, round(seconds*self.fps))))
        ok, image = self.cap.read()
        if not ok:
            raise ValueError("Cannot decode frame.")
        return image

    def samples(self, start, end, rate):
        stride = max(1, round(self.fps / rate))
        initial = max(0, round(start * self.fps))
        self.cap.set(cv.CAP_PROP_POS_FRAMES, initial)
        for idx in range(initial, min(self.count, round(end*self.fps))):
            if (idx-initial) % stride:
                if not self.cap.grab():
                    break
            else:
                ok, image = self.cap.read()
                if not ok:
                    break
                yield idx / self.fps, image
