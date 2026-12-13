"""Offline launcher checks using temporary transcripts and a stub worker."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/termux'))
import transcribe_links as links


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    @patch.dict(os.environ, {}, clear=True)
    def test_invalid_pair_does_not_pin_resume_settings(self):
        args = argparse.Namespace(model=self.root / 'model', optimized=True,
                                  encoder=None, encoder_flash_attn=None,
                                  chunk_seconds=None, max_new=128,
                                  batch_size=2, no_flash_attn=True)
        with self.assertRaisesRegex(ValueError, 'flash attention'):
            links.link_profile(self.root, args)
        self.assertFalse((self.root / 'settings.json').exists())
        args.no_flash_attn = False
        self.assertEqual(links.link_profile(self.root, args)['batch_size'], 2)

    def test_cached_plain_export_and_collision(self):
        dest = self.root / 'out'
        dest.mkdir()
        (dest / 'clip.plain.txt').write_text('keep')
        links.write_transcripts(self.root, [
            dict(start=0, end=1, speaker='S01', text='café')])
        (self.root / 'transcript.plain.txt').unlink()  # older cache
        with patch.object(links, 'ROOT', self.root):
            for _ in range(2):
                self.assertEqual(links.export_named_transcripts(self.root, dest, 'clip'),
                                 dest / 'clip (2).txt')
        self.assertEqual((dest / 'clip.plain.txt').read_text(), 'keep')
        self.assertEqual((dest / 'clip (2).plain.txt').read_text(), 'café\n')

    def test_partial_pair_runs_only_remaining_clip(self):
        clips = [self.root / name for name in ('a.wav', 'b.wav')]
        clips[0].with_suffix('.json').write_text('[{"text":"cached"}]')
        command = [sys.executable, '-c',
                   'import sys; assert len(sys.argv)==2 and sys.argv[1].endswith("b.wav"); print("[]")']
        result = links.transcribe_chunks(clips, command, os.environ.copy(), [])
        self.assertEqual(result, [[{'text': 'cached'}], []])
        self.assertEqual(links.transcribe_chunks(clips, [], {}, []), result)
