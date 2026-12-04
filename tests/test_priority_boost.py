"""The live-mode priority boost (modules/process_priority.py).

Most tests drive PriorityBoost through a fake Win32 layer, so they check the
decisions (what is raised, what falls back, what is restored) on any OS. One
smoke test makes the real calls on Windows, against this test process only."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import process_priority as pp  # noqa: E402

STATUS_PRIVILEGE_NOT_HELD = 0xC0000061 - (1 << 32)  # as a signed NTSTATUS


class FakeApi:
    def __init__(self, cpu=pp.NORMAL_PRIORITY_CLASS, gpu=pp.GPU_NORMAL, hags=True):
        self.cpu = cpu
        self.gpu = gpu
        self.hags = hags
        self.gpu_available = True
        self.refuse_gpu = set()      # levels whose Set returns an error
        self.ignore_gpu = set()      # levels whose Set "succeeds" but doesn't stick
        self.refuse_cpu = False
        self.timer_bit_supported = True
        self.throttling_calls = []
        self.gpu_sets = []

    def get_cpu_class(self):
        return self.cpu

    def set_cpu_class(self, priority_class):
        if self.refuse_cpu:
            return False
        self.cpu = priority_class
        return True

    def set_power_throttling(self, control, state):
        self.throttling_calls.append((control, state))
        if control & pp.THROTTLE_IGNORE_TIMER_RESOLUTION and not self.timer_bit_supported:
            return False
        return True

    def has_gpu_priority(self):
        return self.gpu_available

    def get_gpu_class(self):
        return self.gpu if self.gpu_available else None

    def set_gpu_class(self, level):
        self.gpu_sets.append(level)
        if level in self.refuse_gpu:
            return STATUS_PRIVILEGE_NOT_HELD
        if level not in self.ignore_gpu:
            self.gpu = level
        return 0

    def hags_enabled(self):
        return self.hags


class EnableTest(unittest.TestCase):
    def test_raises_cpu_gpu_and_turns_throttling_off(self):
        api = FakeApi()
        boost = pp.PriorityBoost(api)
        summary = boost.enable()
        self.assertTrue(boost.is_active())
        self.assertEqual(api.cpu, pp.ABOVE_NORMAL_PRIORITY_CLASS)
        self.assertEqual(api.gpu, pp.GPU_HIGH)
        self.assertEqual(api.throttling_calls, [(0x5, 0)])
        self.assertEqual(
            summary,
            "Priority boost on: CPU above normal, background throttling off, GPU high",
        )

    def test_never_asks_for_realtime(self):
        api = FakeApi()
        pp.PriorityBoost(api).enable()
        self.assertNotIn(pp.GPU_REALTIME, api.gpu_sets)
        self.assertNotEqual(api.cpu, pp.HIGH_PRIORITY_CLASS)
        self.assertNotEqual(api.cpu, pp.REALTIME_PRIORITY_CLASS)

    def test_gpu_falls_back_to_above_normal_when_high_is_refused(self):
        api = FakeApi()
        api.refuse_gpu = {pp.GPU_HIGH}
        summary = pp.PriorityBoost(api).enable()
        self.assertEqual(api.gpu, pp.GPU_ABOVE_NORMAL)
        self.assertIn("GPU above normal", summary)

    def test_a_level_that_does_not_read_back_counts_as_refused(self):
        api = FakeApi()
        api.ignore_gpu = {pp.GPU_HIGH}
        summary = pp.PriorityBoost(api).enable()
        self.assertEqual(api.gpu, pp.GPU_ABOVE_NORMAL)
        self.assertIn("GPU above normal", summary)

    def test_gpu_refused_entirely_still_boosts_the_cpu(self):
        api = FakeApi()
        api.refuse_gpu = {pp.GPU_HIGH, pp.GPU_ABOVE_NORMAL}
        boost = pp.PriorityBoost(api)
        summary = boost.enable()
        self.assertEqual(api.gpu, pp.GPU_NORMAL)
        self.assertEqual(api.cpu, pp.ABOVE_NORMAL_PRIORITY_CLASS)
        self.assertIn("GPU unchanged (0xC0000061)", summary)
        boost.disable()
        self.assertEqual(api.gpu, pp.GPU_NORMAL)

    def test_windows_10_retries_throttling_without_the_timer_bit(self):
        api = FakeApi()
        api.timer_bit_supported = False
        summary = pp.PriorityBoost(api).enable()
        self.assertEqual(api.throttling_calls, [(0x5, 0), (0x1, 0)])
        self.assertIn("background throttling off", summary)

    def test_missing_gpu_api_is_fine(self):
        api = FakeApi()
        api.gpu_available = False
        summary = pp.PriorityBoost(api).enable()
        self.assertEqual(api.cpu, pp.ABOVE_NORMAL_PRIORITY_CLASS)
        self.assertIn("GPU priority unavailable", summary)
        self.assertEqual(api.gpu_sets, [])

    def test_a_higher_priority_set_by_the_user_is_kept(self):
        api = FakeApi(cpu=pp.HIGH_PRIORITY_CLASS, gpu=pp.GPU_HIGH)
        boost = pp.PriorityBoost(api)
        summary = boost.enable()
        self.assertEqual(api.cpu, pp.HIGH_PRIORITY_CLASS)
        self.assertEqual(api.gpu, pp.GPU_HIGH)
        self.assertEqual(api.gpu_sets, [])
        self.assertIn("CPU already high", summary)
        boost.disable()
        self.assertEqual(api.cpu, pp.HIGH_PRIORITY_CLASS, "disable lowered the user's priority")
        self.assertEqual(api.gpu, pp.GPU_HIGH)

    def test_enable_twice_keeps_the_first_originals(self):
        api = FakeApi()
        boost = pp.PriorityBoost(api)
        first = boost.enable()
        self.assertEqual(boost.enable(), first)
        self.assertEqual(api.throttling_calls, [(0x5, 0)], "second enable redid the work")
        boost.disable()
        self.assertEqual(api.cpu, pp.NORMAL_PRIORITY_CLASS)
        self.assertEqual(api.gpu, pp.GPU_NORMAL)

    def test_hint_only_when_gpu_scheduling_is_off(self):
        for hags, expect_hint in ((True, False), (None, False), (False, True)):
            boost = pp.PriorityBoost(FakeApi(hags=hags))
            boost.enable()
            self.assertEqual(bool(boost.hint), expect_hint, hags)
            self.assertNotIn("Hardware-accelerated", boost.enable(), "hint leaked into summary")


class DisableTest(unittest.TestCase):
    def test_restores_everything_it_changed(self):
        api = FakeApi()
        boost = pp.PriorityBoost(api)
        boost.enable()
        self.assertEqual(boost.disable(), "Priority boost off")
        self.assertFalse(boost.is_active())
        self.assertEqual(api.cpu, pp.NORMAL_PRIORITY_CLASS)
        self.assertEqual(api.gpu, pp.GPU_NORMAL)
        self.assertEqual(api.throttling_calls[-1], (0, 0))
        self.assertEqual(boost.hint, "")

    def test_disable_without_enable_does_nothing(self):
        api = FakeApi()
        boost = pp.PriorityBoost(api)
        self.assertEqual(boost.disable(), "")
        self.assertEqual(api.throttling_calls, [])
        self.assertEqual(api.gpu_sets, [])

    def test_enable_again_after_disable(self):
        api = FakeApi()
        boost = pp.PriorityBoost(api)
        boost.enable()
        boost.disable()
        boost.enable()
        self.assertEqual(api.cpu, pp.ABOVE_NORMAL_PRIORITY_CLASS)
        self.assertEqual(api.gpu, pp.GPU_HIGH)


class NoApiTest(unittest.TestCase):
    def test_without_windows_everything_is_a_no_op(self):
        boost = pp.PriorityBoost(None)
        self.assertIn("only available on Windows", boost.enable())
        self.assertFalse(boost.is_active())
        self.assertEqual(boost.disable(), "")


@unittest.skipUnless(sys.platform == "win32", "Windows only")
class RealWindowsSmokeTest(unittest.TestCase):
    """The ctypes signatures work, and disable puts the process back."""

    def test_enable_then_disable_restores_this_process(self):
        api = pp.WinApi()
        original_cpu = api.get_cpu_class()
        original_gpu = api.get_gpu_class()
        boost = pp.PriorityBoost(api)
        self.addCleanup(boost.disable)

        summary = boost.enable()
        self.assertTrue(summary.startswith("Priority boost on:"), summary)
        if pp._CPU_RANK.get(original_cpu, 99) < pp._CPU_RANK[pp.ABOVE_NORMAL_PRIORITY_CLASS]:
            self.assertEqual(api.get_cpu_class(), pp.ABOVE_NORMAL_PRIORITY_CLASS)

        boost.disable()
        self.assertEqual(api.get_cpu_class(), original_cpu)
        self.assertEqual(api.get_gpu_class(), original_gpu)


class LoadMonitorTest(unittest.TestCase):
    """When live frames take longer than the camera allows (a game holding
    the GPU), the worker lightens the mask work."""

    def setUp(self):
        self.now = 0.0
        self.monitor = pp.LoadMonitor(30.0, clock=lambda: self.now)

    def feed(self, ms, frames=10, step=0.1):
        busy = None
        for _ in range(frames):
            self.now += step
            busy = self.monitor.update(ms / 1000.0)
        return busy

    def warm_up(self):
        """The first frames of a session, while models load."""
        self.assertFalse(self.feed(3000, frames=pp.LoadMonitor.WARMUP_FRAMES, step=0.2))

    def test_model_loading_at_start_is_not_a_game(self):
        # Seconds-long frames while the models load, then a normal session.
        self.assertFalse(self.feed(3000, frames=20, step=3.0))
        for _ in range(60):
            self.assertFalse(self.feed(20, frames=1, step=0.033))

    def test_waits_for_the_settle_time_before_deciding(self):
        self.assertFalse(self.feed(60, frames=18, step=0.1))   # 1.8 s in: still settling
        self.assertTrue(self.feed(60, frames=20, step=0.1))

    def test_fast_frames_never_turn_busy(self):
        self.warm_up()
        self.assertFalse(self.feed(20, frames=60))

    def test_turns_busy_and_back_with_hysteresis(self):
        self.warm_up()
        self.assertTrue(self.feed(55, frames=40))
        # Light mode saves some time but still over 75% of 33 ms: stay busy.
        self.assertTrue(self.feed(28, frames=60))
        # The game went to the background: well under the budget.
        self.assertFalse(self.feed(15, frames=60))
        self.assertFalse(self.feed(30, frames=60))  # 90% of budget: not busy again

    def test_one_slow_frame_does_not_flip_it(self):
        self.warm_up()
        self.feed(15, frames=40)
        self.assertFalse(self.monitor.update(0.5))
        self.assertFalse(self.feed(15, frames=30))

    def test_reset_clears_the_state(self):
        self.warm_up()
        self.assertTrue(self.feed(60, frames=40))
        self.monitor.reset()
        self.assertFalse(self.monitor.busy)
        self.assertIsNone(self.monitor.average)


if __name__ == "__main__":
    unittest.main()
