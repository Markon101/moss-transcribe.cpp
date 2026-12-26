// Foreground Termux only. Reports event cadence on stdout, device data on stderr.
#include <android/looper.h>
#include <android/sensor.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int64_t boot_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return (int64_t)ts.tv_sec*1000000000 + ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: s25_motion PERIOD_US SECONDS\n");
        return 2;
    }
    const int period = atoi(argv[1]), seconds = atoi(argv[2]);
    if (period < 0 || period > 1000000 || seconds < 1 || seconds > 90) return 2;
    ALooper *loop = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
    ASensorManager *manager = ASensorManager_getInstanceForPackage("com.termux");
    if (!manager || !loop) return 1;
    ASensorEventQueue *q = ASensorManager_createEventQueue(manager, loop, 1, NULL, NULL);
    if (!q) return 1;
    const int types[] = {ASENSOR_TYPE_ACCELEROMETER, ASENSOR_TYPE_GYROSCOPE};
    const ASensor *s[2];
    int counts[2] = {0};
    for (int i = 0; i < 2; i++) {
        s[i] = ASensorManager_getDefaultSensor(manager, types[i]);
        if (!s[i]) {
            fprintf(stderr, "missing type %d\n", types[i]);
            continue;
        }
        int status = ASensorEventQueue_registerSensor(q, s[i], period, 0);
        fprintf(stderr, "type=%d name=%s vendor=%s min_us=%d requested_us=%d register=%d\n",
                types[i], ASensor_getName(s[i]), ASensor_getVendor(s[i]),
                ASensor_getMinDelay(s[i]), period, status);
    }
    puts("type,event_ns,received_ns,x,y,z");
    int64_t end = boot_ns() + (int64_t)seconds*1000000000;
    while (boot_ns() < end) {
        if (ALooper_pollOnce(100, NULL, NULL, NULL) == ALOOPER_POLL_ERROR) break;
        ASensorEvent events[128];
        ssize_t n;
        while ((n = ASensorEventQueue_getEvents(q, events, 128)) > 0) {
            for (int i=0; i<n; i++) {
                ASensorEvent *e = &events[i];
                if (e->type != types[0] && e->type != types[1]) continue;
                counts[e->type == types[1]]++;
                printf("%d,%" PRId64 ",%" PRId64 ",%.8g,%.8g,%.8g\n", e->type,
                       e->timestamp, boot_ns(), e->data[0], e->data[1], e->data[2]);
            }
        }
    }
    for (int i=0; i<2; i++) if (s[i]) ASensorEventQueue_disableSensor(q, s[i]);
    ASensorManager_destroyEventQueue(manager, q);
    fprintf(stderr, "accel=%d gyro=%d\n", counts[0], counts[1]);
    return counts[0] && counts[1] ? 0 : 1;
}
