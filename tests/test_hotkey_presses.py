"""Hotkeys while a game has focus (modules/face_hotkeys.py).

Games that take raw keyboard input with Windows hotkeys switched off never
let WM_HOTKEY through, so the hotkey thread also polls the bound keys. These
tests check that each press fires exactly once whichever way it is seen."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.face_hotkeys import PressTracker, combo_down, win32_codes  # noqa: E402

VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN = 0x11, 0x12, 0x10, 0x5B


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class ComboDownTest(unittest.TestCase):
    def check(self, combo, held):
        flags, vk = win32_codes(combo)
        return combo_down(flags, vk, lambda key: key in held)

    def test_exact_combination(self):
        one = ord("1")
        self.assertTrue(self.check("Ctrl+Alt+1", {VK_CONTROL, VK_MENU, one}))
        self.assertFalse(self.check("Ctrl+Alt+1", {VK_CONTROL, one}))          # Alt missing
        self.assertFalse(self.check("Ctrl+Alt+1", {VK_CONTROL, VK_MENU}))      # key missing
        self.assertFalse(self.check("Ctrl+Alt+1", {VK_CONTROL, VK_MENU, VK_SHIFT, one}))  # extra
        self.assertTrue(self.check("Ctrl+Num1", {VK_CONTROL, 0x61}))
        self.assertTrue(self.check("Win+F5", {VK_LWIN, 0x74}))
        self.assertTrue(self.check("F9", {0x78}))
        self.assertFalse(self.check("F9", {VK_CONTROL, 0x78}))


class PressTrackerTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.tracker = PressTracker(self.clock)

    def poll(self, down, after=0.015):
        self.clock.now += after
        return self.tracker.on_poll("a", down)

    def test_message_then_polls_fire_once(self):
        self.assertTrue(self.tracker.on_message("a"))
        self.assertFalse(any(self.poll(True) for _ in range(10)))
        self.assertFalse(self.poll(False))
        # The next press fires again.
        self.assertTrue(self.tracker.on_message("a"))

    def test_polling_alone_fires_after_the_grace_period(self):
        self.assertFalse(self.poll(True))          # first seen: wait for WM_HOTKEY
        self.assertFalse(self.poll(True))          # 15 ms
        self.assertTrue(self.poll(True, after=0.03))  # past 40 ms: nothing came
        self.assertFalse(self.poll(True))          # still the same press
        self.assertFalse(self.poll(False))
        self.assertFalse(self.poll(True))
        self.assertTrue(self.poll(True, after=0.05))  # a second press

    def test_message_arriving_during_the_grace_period_wins(self):
        self.assertFalse(self.poll(True))
        self.assertTrue(self.tracker.on_message("a"))
        self.assertFalse(any(self.poll(True, after=0.05) for _ in range(5)))

    def test_late_message_after_polling_fired_is_ignored(self):
        self.poll(True)
        self.assertTrue(self.poll(True, after=0.05))
        self.assertFalse(self.tracker.on_message("a"))

    def test_actions_are_independent_and_forget_resets(self):
        self.assertTrue(self.tracker.on_message("a"))
        self.assertTrue(self.tracker.on_message("b"))
        self.assertFalse(self.tracker.on_message("a"))
        self.tracker.forget()
        self.assertTrue(self.tracker.on_message("a"))


if __name__ == "__main__":
    unittest.main()
