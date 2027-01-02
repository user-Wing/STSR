import json
import unittest
from unittest.mock import patch

from video import probe, timing


class TimelineTest(unittest.TestCase):
    @patch('video.sp.check_output')
    def test_reordered_packets_and_missing_tick(self, ffprobe):
        ffprobe.return_value = json.dumps({
            'streams': [{'avg_frame_rate': '24000/1001'}],
            'format': {'start_time': '0.083'},
            'packets': [{'pts_time': '0.083'}, {}, {'pts_time': '0.167'},
                        {'pts_time': '0.125'}, {'pts_time': '0.250'}],
        })
        src, pts = probe('clip.mkv', 0.04)
        self.assertEqual(len(pts), 3)
        self.assertEqual(timing(pts, src['avg_frame_rate']), r',setpts=PTS+1*gte(N\,2)')
        _, pts = probe('clip.mkv', limit=3)
        self.assertEqual(timing(pts, src['avg_frame_rate']), '')
        with self.assertRaises(ValueError):
            probe('clip.mkv', limit=5)

    def test_unrepresentable_timestamps(self):
        for pts in ([0, 0], [0, 0.020]):
            with self.assertRaises(ValueError):
                timing(pts, '24/1')


if __name__ == '__main__':
    unittest.main()
