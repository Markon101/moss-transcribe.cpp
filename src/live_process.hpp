#ifndef MT_LIVE_PROCESS_HPP
#define MT_LIVE_PROCESS_HPP

#if defined(__linux__)
#include <csignal>
#include <cstdlib>
#include <sys/prctl.h>
#include <unistd.h>
#endif

namespace mt {

// Optional supervisor PID also closes the race where it exits before the child
// finishes exec. Backgrounding the Android activity does not change parentage.
inline bool prepare_live_process(bool ephemeral) {
#if defined(__linux__)
    if (const char* parent = std::getenv("MTD_LIVE_PARENT_PID")) {
        char* end = nullptr;
        const long expected = std::strtol(parent, &end, 10);
        if (expected <= 0 || *end || prctl(PR_SET_PDEATHSIG, SIGTERM, 0, 0, 0) != 0 ||
            getppid() != expected) return false;
    }
    if (ephemeral && prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0) return false;
#else
    (void)ephemeral;
#endif
    return true;
}

}  // namespace mt

#endif
