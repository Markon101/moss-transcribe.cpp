"""Offline regression checks. Never open a microphone or start a model."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from glossary_probe import suggestions
from projector_delta import canonical, interpolate
from stereo_replay import track, render


class ProbeTests(unittest.TestCase):
    def test_ambiguous_spelling_and_silence(self):
        self.assertIsNone(suggestions('', ['Cedarhurst']))
        self.assertIsNone(suggestions('Cedarhurst', ['Cedarhurst']))
        self.assertIsNone(suggestions('Cedarherst', ['Cedarhurst', 'Cedarharst']))
        self.assertEqual(suggestions('in Cedarherst', ['Cedarhurst'])['candidate'], 'Cedarhurst')

    def test_split_and_close_decoy(self):
        self.assertEqual(suggestions('the micro scope', ['microscope'])['candidate'], 'microscope')
        self.assertIsNone(suggestions('micro scope', ['microscope', 'microscopx']))

    def test_interpolation(self):
        x = np.arange(12, dtype='f4')
        y = x[::-1]
        np.testing.assert_array_equal(interpolate(x,y,1), y)
        np.testing.assert_array_equal(interpolate(x,y,0), x)
        np.testing.assert_array_equal(interpolate(x,y,.5), np.full(12,5.5))
        with self.assertRaises(ValueError):
            interpolate(x, y[:-1], .5)
        with self.assertRaises(ValueError):
            interpolate(x, y*np.nan, .5)
        self.assertEqual(canonical('thinker.audio_tower.proj2.bias'), 'model.multi_modal_projector.linear_2.bias')

    def test_track_known_synthetic_delays(self):
        signal = np.random.default_rng(184).normal(size=16000)*100
        for delay in (-4,0,4):
            x = np.column_stack((signal, np.roll(signal,delay)))
            estimated = list(track(x,16000))
            self.assertEqual(set(estimated[2:]),{delay})
            out = render(x,16000,estimated)
            np.testing.assert_allclose(out[640:-8],signal[640:-8])
        for gated in (True,False):
            self.assertEqual(set(track(np.zeros((3200,2)),16000,gated)),{0})


if __name__ == '__main__':
    unittest.main()
