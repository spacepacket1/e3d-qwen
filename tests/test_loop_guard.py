import unittest
from types import SimpleNamespace as R
from loop_guard import detect_repetition_loop, consume_with_loop_guard


class Detector(unittest.TestCase):
    def test_real_world_scout_loop(self):
        text = '{"a":1,"why":"reflexive' + " + REFLEXIVE_CROWDING" * 40
        self.assertIsNotNone(detect_repetition_loop(text))

    def test_normal_json_does_not_trip(self):
        rows = ",".join('{"symbol":"T%d","score":%d,"liq":%d.5}' % (i, i * 7 % 100, i * 13) for i in range(80))
        self.assertIsNone(detect_repetition_loop('{"candidates":[' + rows + "]}"))

    def test_short_repeated_tokens_are_fine(self):
        self.assertIsNone(detect_repetition_loop("[" + "0," * 300 + "1]"))
        self.assertIsNone(detect_repetition_loop("x" + " " * 400))
        self.assertIsNone(detect_repetition_loop("| --- " * 10 + "|\n| a | b |"))  # a realistic 10-column table separator

    def test_requires_enough_repeats(self):
        self.assertIsNone(detect_repetition_loop("start " + "ABCDEFGHIJ" * 5))  # 50 chars, 5 repeats
        self.assertIsNotNone(detect_repetition_loop("start " + "ABCDEFGHIJ" * 30))

    def test_loop_must_be_at_the_end(self):
        text = "x" + "REFLEXIVE_CROWDING + " * 40 + "and then it recovered with fresh, different text here."
        self.assertIsNone(detect_repetition_loop(text))

    def test_long_unit_loop(self):
        unit = "The quick brown fox, which is not a token, jumps over the lazy dog; "
        self.assertIsNotNone(detect_repetition_loop("intro " + unit * 10))

    def test_empty_and_short(self):
        self.assertIsNone(detect_repetition_loop(""))
        self.assertIsNone(detect_repetition_loop("abc"))


class Consume(unittest.TestCase):
    def stream(self, segments, record):
        class Stream:
            def __iter__(self_inner):
                for seg in segments:
                    record["pulled"] += 1
                    yield R(text=seg)
            def close(self_inner):
                record["closed"] = True
        return Stream()

    def test_stops_early_on_a_loop_and_closes_the_stream(self):
        rec = {"pulled": 0, "closed": False}
        segs = ["intro "] + ["REFLEXIVE_CROWDING + "] * 5000
        text, unit, n = consume_with_loop_guard(self.stream(segs, rec), check_every=8)
        self.assertIsNotNone(unit)
        self.assertLess(rec["pulled"], 200)  # nowhere near all 5001 segments
        self.assertTrue(rec["closed"])
        self.assertTrue(text.startswith("intro REFLEXIVE"))

    def test_clean_output_is_returned_whole(self):
        rec = {"pulled": 0, "closed": False}
        segs = ['{"k":%d},' % i for i in range(300)]
        text, unit, n = consume_with_loop_guard(self.stream(segs, rec), check_every=8)
        self.assertIsNone(unit)
        self.assertEqual(text, "".join(segs))
        self.assertEqual(n, 300)


if __name__ == "__main__":
    unittest.main()
