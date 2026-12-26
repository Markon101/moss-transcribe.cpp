import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MicrophoneInfo;
import android.media.AudioDeviceInfo;

public class S25Routes {
    static void inspect(int preset, int rate, int channels) throws Exception {
        int mask = channels == 2 ? AudioFormat.CHANNEL_IN_STEREO : AudioFormat.CHANNEL_IN_MONO;
        int pcm = AudioFormat.ENCODING_PCM_16BIT;
        int buffer = AudioRecord.getMinBufferSize(rate, mask, pcm);
        AudioRecord recorder = new AudioRecord.Builder().setAudioSource(preset)
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate)
                .setEncoding(pcm).setChannelMask(mask).build())
            .setBufferSizeInBytes(Math.max(rate * channels / 4, buffer)).build();
        try {
            recorder.startRecording();
            short[] data = new short[rate * channels / 2];
            int n = recorder.read(data, 0, data.length, AudioRecord.READ_BLOCKING);
            if (n <= 0) throw new IllegalStateException("read returned " + n);
            AudioDeviceInfo device = recorder.getRoutedDevice();
            int unequal = 0, nonzero = 0;
            for (int i=0; i<n; i+=channels) {
                if (data[i] != 0) nonzero++;
                if (channels == 2 && i+1<n && data[i] != data[i+1]) unequal++;
            }
            System.out.println("source=" + preset + " rate=" + recorder.getSampleRate()
                + " channels=" + recorder.getChannelCount() + " device=" + (device == null ? "unknown" : device.getId())
                + " frames=" + n/channels + " nonzero0=" + nonzero + " unequal=" + unequal);
            for (MicrophoneInfo mic : recorder.getActiveMicrophones()) {
                MicrophoneInfo.Coordinate3F p = mic.getPosition();
                System.out.println("  " + mic.getDescription() + " id=" + mic.getId()
                    + " xyz=" + p.x + "," + p.y + "," + p.z + " mapping=" + mic.getChannelMapping());
            }
        } finally {
            recorder.release();
        }
    }
    public static void main(String[] args) {
        int errors = 0;
        int[][] tests = {{6,16000,1}, {6,48000,2}, {1,48000,2}, {9,48000,2},
                         {5,48000,2}, {9,96000,2}};
        for (int[] t : tests) {
            try { inspect(t[0], t[1], t[2]); }
            catch (Exception e) { System.err.println(e); errors++; }
        }
        System.exit(errors == 0 ? 0 : 1);
    }
}
