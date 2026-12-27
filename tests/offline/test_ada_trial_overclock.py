#!/usr/bin/env python3
"""The Ada trial's clock offset stage and its result checker, without a GPU."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/ada_single_gpu_trial.sh"
sys.path.insert(0, str(ROOT / "tools"))

import clock_offset_check as check  # noqa: E402

# step records its name, and writes a sysfs value for real; FAIL names the steps that fail and with which code
STUBS = r"""
set -u
log() { :; }
step() {
    local name=$1; shift 2
    echo "step $name" >> "$RUN/calls"
    STEP_RC=0
    case "$name" in
        *_set|oc_reset) [ "$5" = /sys/module/nvidia_rs/parameters ] && echo "write $6 $7" >> "$RUN/calls" ;;
    esac
    case " $FAIL " in *" $name="*) STEP_RC=${FAIL##*"$name="}; STEP_RC=${STEP_RC%% *} ;; esac
    if [ "$name" = nvenc ]; then echo "nvenc: 16 of 16 simultaneous encodes complete, 1 distinct output(s)" > "$RUN/nvenc.out"; fi
    return "$STEP_RC"
}
gate() { case "$STEP_RC" in 124|137) finish "$1 timed out" ;; esac; }
required() { [ "$STEP_RC" -eq 0 ] || echo "required $1" >> "$RUN/calls"; }
finish() { echo "finish $1"; exit 9; }
NS=(ns) PREP=/prep REPO=/repo BDF=0000:01:00.0
B_TENSOR=1 B_OC_SET=1 B_OC=1 B_NVENC=1 NVENC_STREAMS=16
"""


def functions(*names):
    source = SCRIPT.read_text()
    return "\n".join(re.search(rf"(?ms)^{name}\(\) \{{.*?^\}}", source).group() for name in names)


class TrialStage(unittest.TestCase):
    def shell(self, command, body, fail="", steps="60:0 120:0 120:500"):
        with tempfile.TemporaryDirectory() as run:
            result = subprocess.run(
                ["bash", "-c", STUBS + body + "\n" + command],
                env={"PATH": "/usr/bin:/bin", "RUN": run, "FAIL": fail, "OC_STEPS": steps},
                capture_output=True, text=True, check=False, timeout=60)
            calls = Path(run) / "calls"
            return result, calls.read_text().splitlines() if calls.exists() else []


class TestOverclockStage(TrialStage):
    def stage(self, **kwargs):
        return self.shell('overclock_stage; echo "$OC_OK $OC_VERDICT"',
                          functions("oc_set", "oc_check", "overclock_stage"), **kwargs)

    def test_every_step_is_checked_and_the_offsets_go_back_to_zero(self):
        result, calls = self.stage()
        self.assertEqual(result.stdout.strip(),
                         "1 clock offsets good up to 120:500, back at 0:0 rc 0; "
                         "nvenc: 16 of 16 simultaneous encodes complete, 1 distinct output(s)", result.stderr)
        self.assertEqual(calls, [
            "step tensor", "step oc0",
            "step oc1_set", "write 60 0", "step oc1", "step oc2_set", "write 120 0", "step oc2",
            "step oc3_set", "write 120 500", "step oc3",
            "step oc_reset", "write 0 0", "step oc_final", "step nvenc"])

    def test_first_wrong_result_ends_the_series_at_zero_offsets(self):
        result, calls = self.stage(fail="oc2=1")
        self.assertEqual(result.stdout.strip(), "0 clock offsets 120:0 failed (rc 1), last good 60:0")
        self.assertEqual(calls[-3:], ["step oc2", "step oc_reset", "write 0 0"])

    def test_nothing_is_raised_when_stock_clocks_already_fail(self):
        result, calls = self.stage(fail="oc0=1")
        self.assertTrue(result.stdout.startswith("0 results wrong"), result.stdout)
        self.assertEqual(calls, ["step tensor", "step oc0"])

    def test_wrong_result_after_the_reset_fails(self):
        result, calls = self.stage(fail="oc_final=1")
        self.assertTrue(result.stdout.startswith("0 "), result.stdout)
        self.assertNotIn("step nvenc", calls)

    def test_timeout_stops_the_trial(self):
        result, calls = self.stage(fail="oc1=124")
        self.assertEqual((result.returncode, calls[-1]), (9, "step oc1"))

    def test_offset_that_cannot_be_written_stops_the_trial(self):
        result, _ = self.stage(fail="oc1_set=1")
        self.assertEqual(result.returncode, 9)
        self.assertIn("could not be set", result.stdout)

    def test_offsets_are_bounded(self):
        for steps, valid in (("60:0 120:0 120:500 120:1000", True), ("0:0", True), ("200:2000", True),
                             ("201:0", False), ("0:2001", False), ("1200:0", False), ("-50:0", False), ("60", False),
                             ("60:0:0", False), ("060:0", False), ("60:0 x", False), ("", False)):
            with self.subTest(steps=steps):
                result, _ = self.shell('oc_steps_valid "$OC_STEPS"', functions("oc_steps_valid"), steps=steps)
                self.assertEqual(result.returncode == 0, valid)

    def test_default_steps_are_valid(self):
        default = re.search(r"^OC_STEPS=\$\{OC_STEPS:-(.*)\}$", SCRIPT.read_text(), re.M).group(1)
        result, _ = self.shell('oc_steps_valid "$OC_STEPS"', functions("oc_steps_valid"), steps=default)
        self.assertEqual(result.returncode, 0)


class TestClockOffsetCheck(unittest.TestCase):
    def test_waits_until_the_offsets_are_there(self):
        now = [0.0]
        reads = iter([{"core": 0, "mem": 0}, {"core": 60, "mem": 0}, {"core": 60, "mem": 500}])
        got = check.wait_for_offsets(lambda: next(reads), {"core": 60, "mem": 500},
                                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        self.assertEqual(got, {"core": 60, "mem": 500})

    def test_gives_up_at_the_timeout(self):
        now = [0.0]
        got = check.wait_for_offsets(lambda: {"core": 0, "mem": None}, {"core": 0, "mem": 0}, timeout_s=2,
                                     sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
        self.assertFalse(check.offsets_match(got, {"core": 0, "mem": 0}), "an unreadable offset is not 0")

    def test_expected_offset_can_be_left_open(self):
        self.assertTrue(check.offsets_match({"core": 45, "mem": 0}, {"core": None, "mem": 0}))

    def test_digest_missing_from_the_reference_is_an_error(self):
        self.assertEqual(check.digest_errors({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "x"}), ["b", "c"])

    def test_summary_skips_values_nvml_does_not_give(self):
        got = check.summarize([{"core_mhz": 100, "power_w": None}, {"core_mhz": 300}, {"core_mhz": 200}])
        self.assertEqual((got["core_mhz"], got["power_w"]), (200, None))


if __name__ == "__main__":
    unittest.main()
