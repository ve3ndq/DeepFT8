import unittest

from deepft8.research.contest_cli import decode, parse_output


class ContestCliTests(unittest.TestCase):
    def test_parses_decoder_line_and_preserves_raw(self):
        raw = '123456 -12 1.25 1450 ~ CQ K1ABC FN20\n'
        self.assertEqual(parse_output(raw, 30.0), {
            'messages': [{'text': 'CQ K1ABC FN20', 'hz': 1450, 'start': 1.75}],
            'seconds': 30.0, 'raw': raw})

    def test_time_is_slot_relative_not_utc(self):
        raw = '235959 -5 14.75 700 ~ W1AW K1ABC -10\n'
        self.assertEqual(parse_output(raw, 30)['messages'][0]['start'], 15.25)

    def test_service_column_and_suppressed_candidates(self):
        line = '000000 -19 -0.0  259 ~ CQ W4VPK FM02             *\n'
        raw = line + '<DecodeDeleted>' + line
        self.assertEqual(parse_output(raw, 1)['messages'],
                         [{'text':'CQ W4VPK FM02','hz':259,'start':0.5}])

    def test_non_decode_lines_are_retained_but_not_messages(self):
        raw = 'decoder diagnostic\n'
        self.assertEqual(parse_output(raw, 15)['messages'], [])
        self.assertEqual(parse_output(raw, 15)['raw'], raw)

    def test_malformed_decode_candidate_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_output('123456 xx 1.0 700 ~ CQ K1ABC FN20\n', 15)

    def test_missing_input_fails(self):
        with self.assertRaises(FileNotFoundError):
            decode('/not/a/recording.wav')


if __name__ == '__main__':
    unittest.main()
