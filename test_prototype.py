import unittest

import cv2 as cv
import numpy as np

from timeline import Stabilizer, diff, split_two
from app import screen_cell, source_cell, axis_label
from vision import Board, checker, detect, manual, read_position

def position(*entries):
    a = [0]*64
    for i,c in entries:
        a[i]=c
    return tuple(a)

def render(pos):
    im=np.zeros((400,400,3),np.uint8)
    for r in range(8):
        for c in range(8):
            im[r*50:(r+1)*50,c*50:(c+1)*50] = (85,118,152) if (r+c)%2 else (160,202,234)
            if pos[r*8+c]:
                cv.circle(im,(c*50+25,r*50+25),19,(244,244,244) if pos[r*8+c]>0 else (24,24,24),-1)
    return im

class PrototypeTest(unittest.TestCase):
    def test_rotation_mapping_and_labels(self):
        for turn in range(4):
            for i in range(64):
                self.assertEqual(source_cell(*screen_cell(i, turn), turn), i)
        self.assertEqual(screen_cell(0, 1), (0, 7))
        self.assertEqual(screen_cell(7, 1), (7, 7))
        self.assertEqual(axis_label(source_cell(0, 0, 1), True), "a")
        self.assertEqual(axis_label(source_cell(7, 0, 1), False), "1")

    def test_piece_matching_square_with_visible_rim(self):
        im = render(position())
        cv.ellipse(im, (75,29), (18,15), 0,0,360, (38,38,38), -1)
        cv.ellipse(im, (75,17), (17,11), 0,0,360, (100,110,120), -1)
        im[250:300,100:150] = (195,195,195)
        cv.ellipse(im, (125,279), (18,15), 0,0,360, (105,105,105), -1)
        cv.ellipse(im, (125,267), (17,11), 0,0,360, (211,211,211), -1)
        self.assertEqual(read_position(im, 1), position((1,-1), (42,1)))

    def test_short_visible_window(self):
        first = position((42,1), (21,-1))
        middle = position((35,1), (21,-1))
        last = position((35,1), (30,-1))
        def observed(rate):
            stabilizer = Stabilizer(4)
            events = []
            for j in range(rate*3):
                t = j/rate
                obs = first if t < .8 else middle if t < 1.2 else last
                event = stabilizer.push(t, obs)
                if event is not None:
                    events.append(event.position)
            return events
        self.assertNotIn(middle, observed(5))
        self.assertIn(middle, observed(10))

    def test_auto_and_read(self):
        p=position((1,-1),(10,-1),(42,1),(55,1))
        frame=np.full((460,640,3),25,np.uint8)
        frame[30:430,120:520]=render(p)
        b=detect(frame)
        self.assertIsNotNone(b)
        self.assertEqual(read_position(b.warp(frame),b.parity),p)

    def test_manual_perspective(self):
        p=position((1,-1),(10,-1),(42,1),(55,1))
        src=np.float32([[0,0],[399,0],[399,399],[0,399]])
        q=np.float32([[190,60],[470,61],[565,410],[68,410]])
        frame=cv.warpPerspective(render(p),cv.getPerspectiveTransform(src,q),(640,460))
        b=manual(frame,q)
        self.assertGreater(checker(b.warp(frame))[0],20)
        self.assertEqual(read_position(b.warp(frame),b.parity),p)

    def test_auto_rotated_with_local_glare(self):
        p = position((1,-1), (10,-1), (42,1), (55,1))
        src = np.float32([[0,0],[399,0],[399,399],[0,399]])
        q = np.float32([[100,182],[383,55],[553,250],[266,419]])
        frame = cv.warpPerspective(render(p), cv.getPerspectiveTransform(src,q),
                                   (640,460), borderValue=(25,25,25))
        yy, xx = np.mgrid[:460,:640]
        glow = 75*np.exp(-((xx-320)**2 + (yy-175)**2)/15000)
        frame = np.clip(frame.astype(float)+glow[...,None],0,255).astype(np.uint8)
        b = detect(frame)
        self.assertIsNotNone(b)
        overlap = cv.intersectConvexConvex(q,b.corners)[0]
        self.assertGreater(overlap/(cv.contourArea(q)+cv.contourArea(b.corners)-overlap), .9)
        self.assertEqual(read_position(b.warp(frame),b.parity),p)

    def test_nearer_board_with_two_boards(self):
        p = position((1,-1), (10,-1), (42,1), (55,1))
        other = position((3,1), (6,-1))
        frame = np.full((640,640,3),25,np.uint8)
        frame[20:180,240:400] = cv.resize(render(other),(160,160))
        frame[220:620,120:520] = render(p)
        b = detect(frame)
        self.assertIsNotNone(b)
        self.assertEqual(read_position(b.warp(frame),b.parity),p)

    def test_wait_for_stable_and_discard_hand(self):
        a,b=position((17,-1),(42,1)),position((17,-1),(35,1))
        f=Stabilizer(3)
        self.assertIsNone(f.push(0,a))
        self.assertIsNone(f.push(1,a))
        self.assertEqual(f.push(2,a).kind,'initial')
        self.assertIsNone(f.push(3,b))
        self.assertIsNone(f.push(4,None))
        self.assertIsNone(f.push(5,b))
        self.assertIsNone(f.push(6,b))
        self.assertEqual(f.push(7,b).notation,'c3-d4')
        self.assertIsNone(f.push(8,b))

    def test_capture_and_unknown(self):
        a=position((42,1),(35,-1),(1,-1))
        b=position((28,1),(1,-1))
        e=diff(a,b,13)
        self.assertEqual((e.kind,e.notation,e.removed),('move','c3:e5',(35,)))
        e=diff(a,position((18,1),(1,-1)),16)
        self.assertEqual(e.kind,'review')
        self.assertIsNone(e.origin)

    def test_two_moves_from_one_sample(self):
        before=position((42,1),(21,-1))
        after=position((35,1),(30,-1))
        first,second=split_two(before,after,12.6,1)
        self.assertEqual((first.color,first.notation),(-1,'f6-g5'))
        self.assertEqual((second.color,second.notation),(1,'c3-d4'))
        self.assertEqual(first.position,position((42,1),(30,-1)))
        self.assertEqual(second.position,after)
        self.assertEqual(first.time,second.time)
        self.assertTrue(first.inferred_order and second.inferred_order)
        self.assertEqual(split_two(before,after,12.6,None),())

    def test_split_rejects_blocked_diagonal(self):
        before=position((42,1),(21,-1),(30,-1))
        after=position((35,1),(39,-1),(30,-1))
        self.assertEqual(split_two(before,after,12.6,1),())

if __name__ == '__main__':
    unittest.main()
