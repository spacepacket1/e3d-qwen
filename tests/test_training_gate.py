import unittest
from datetime import datetime, timezone, timedelta
from training_gate import decide

NOW = datetime(2026, 10, 26, tzinfo=timezone.utc)
def entry(real, days_ago):
    return {"real_count": real, "ts": (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")}

class Gate(unittest.TestCase):
    def test_unchanged_data_skips(self):
        ok, why = decide("harvest", 1842, entry(1842, 1), NOW)
        self.assertFalse(ok); self.assertIn("0 new", why)
    def test_small_growth_skips(self):
        self.assertFalse(decide("scout", 1621 + 11, entry(1621, 1), NOW)[0])
    def test_enough_growth_trains(self):
        self.assertTrue(decide("scout", 1621 + 50, entry(1621, 3), NOW)[0])
    def test_stale_baseline_forces_refresh(self):
        ok, why = decide("harvest", 1843, entry(1842, 30), NOW)
        self.assertTrue(ok); self.assertIn("30 days ago", why)
    def test_no_history_trains(self):
        self.assertTrue(decide("scout", 100, None, NOW)[0])
    def test_unknown_current_count_does_not_gate(self):
        self.assertTrue(decide("scout", None, entry(1621, 1), NOW)[0])
    def test_force_overrides(self):
        self.assertTrue(decide("harvest", 1842, entry(1842, 1), NOW, force=True)[0])
    def test_shrinking_data_skips(self):
        self.assertFalse(decide("scout", 1500, entry(1621, 2), NOW)[0])
    def test_bad_timestamp_falls_back_to_growth_rule(self):
        e = {"real_count": 100, "ts": "garbage"}
        self.assertFalse(decide("scout", 110, e, NOW)[0])
        self.assertTrue(decide("scout", 200, e, NOW)[0])

if __name__ == "__main__":
    unittest.main()
