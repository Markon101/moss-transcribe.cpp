"""Offline checks for the pinned public pilot, with no model or microphone."""
import hashlib
import json
import math
import statistics
import sys
import unittest
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from score_asr import rows

BASE = ROOT / '.cache/asr'


def pcm(suite, ref):
    path = BASE / suite / (ref['id']+'.wav')
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError(path)
    with wave.open(str(path)) as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth()) != (16000,1,2):
            raise ValueError('format')
        if w.getnframes() != 16000*ref['seconds']:
            raise ValueError('duration')
        return array('h', w.readframes(w.getnframes()))


class TestPilot(unittest.TestCase):
    @unittest.skipUnless((BASE/'pilot/manifest.jsonl').exists(), 'prepare_cv.mjs needed')
    def test_sources(self):
        refs = rows(BASE/'pilot/manifest.jsonl')
        self.assertEqual(len(refs),19)
        self.assertFalse(any(pcm('pilot',refs['control-silence'])))
        for ref in refs.values():
            if ref['condition'] != 'original':
                continue
            x = pcm('pilot',ref)
            soft = pcm('pilot',refs[ref['source']+'-minus24dB'])
            noisy = pcm('pilot',refs[ref['source']+'-white10dB'])
            self.assertEqual(len(x),len(soft))
            self.assertEqual(len(x),len(noisy))
            power = sum(v*v for v in x)
            self.assertAlmostEqual(10*math.log10(sum(v*v for v in soft)/power),-24,delta=.05)
            gain = sum(a*b for a,b in zip(x,noisy))/power
            error = sum((gain*a-b)**2 for a,b in zip(x,noisy))
            self.assertAlmostEqual(10*math.log10(power*gain**2/error),10,delta=.15)

    @unittest.skipUnless((BASE/'array/manifest.jsonl').exists(), 'prepare_array_probe.py needed')
    def test_array(self):
        refs = rows(BASE/'array/manifest.jsonl')
        self.assertEqual(len(refs),18)
        for ref in refs.values():
            pcm('array', ref)
        for condition, db in [('single',-5), ('aligned',-2)]:
            values = [r['signal_to_error_db'] for r in refs.values() if r['condition']==condition]
            self.assertEqual(len(values),6)
            self.assertAlmostEqual(statistics.mean(values),db,delta=.06)


if __name__ == '__main__':
    unittest.main()
