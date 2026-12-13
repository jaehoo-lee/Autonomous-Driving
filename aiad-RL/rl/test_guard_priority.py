"""Regression tests for the camera guard. Run with python rl/test_guard_priority.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assignment3"))
from rlpkg.guard import Guard, SteerGuard, RED, GREEN, STOP, VEH


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.guard = Guard()
        self.shield = SteerGuard(release=0)
        self.seg = np.full((180, 320), 2, np.uint8)
        self.seg[50:55, 210:220] = RED
        self.seg[145:150, 30:95] = STOP
        self.seg[125:, 100:220] = VEH

    def drive(self):
        return self.guard.command(self.shield, self.seg, 0., 0., 0., 40.)

    def test_red_before_escape(self):
        self.drive()
        self.drive()
        # The line has moved below the field of view while the panel remains red.
        self.seg[self.seg == STOP] = 2
        _, speed, action = self.drive()
        self.assertIn(action, ('release', 'creep'))
        self.assertEqual(speed, 0.)

    def test_escape_after_green(self):
        self.drive()
        self.drive()
        self.seg[50:55, 210:220] = GREEN
        self.assertGreater(self.drive()[1], 0.)

    def test_clear_road(self):
        self.seg.fill(2)
        self.assertEqual(self.drive(), (0., 40., ''))

    def test_acceleration_only_on_clear_straights(self):
        self.seg.fill(2)
        def speed(steer=0., target=55.):
            return self.guard.command(self.shield, self.seg, 50., 0., steer, target)[1]
        self.assertEqual(speed(), 65.)
        self.assertEqual(speed(steer=6.), 55.)
        self.assertEqual(speed(target=45.), 45.)
        self.seg[95, 0] = VEH
        self.assertLessEqual(speed(), 55.)

    def test_recent_vehicle_limits_turn_on_its_side_only(self):
        for side in (-1, 1):
            self.guard.reset()
            self.seg.fill(2)
            region = slice(0, 20) if side < 0 else slice(300, 320)
            self.seg[125:130, region] = VEH
            def turn(sign, v=12.):
                return self.guard.command(self.shield, self.seg, v, 15.*sign, 25.*sign, 20.)[0]
            turn(side)
            self.seg.fill(2)
            self.assertEqual(turn(side), 14.*side)
            self.assertEqual(turn(-side), -25.*side)
            self.assertEqual(turn(side, 50.), 25.*side)
            for _ in range(12):
                self.assertEqual(turn(side), 14.*side)
            self.assertEqual(turn(side), 25.*side)

    def test_reset_forgets_passing_vehicle(self):
        self.seg.fill(2)
        self.seg[125:130, :20] = VEH
        self.drive()
        self.guard.reset()
        self.assertEqual((self.guard.left_recent, self.guard.right_recent), (0, 0))

    def test_straight_hit(self):
        pts = np.array([[5., 0.]])
        # Front plus margin is 3 m. Strict inequality gives first hit at 0.25 s.
        hit = self.shield.hits(pts, 10., 0., np.array([0.]))
        self.assertAlmostEqual(float(hit[0]), .25)


if __name__ == '__main__':
    unittest.main()
