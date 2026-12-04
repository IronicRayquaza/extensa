#pragma once

#include <cstdio>
#include <cstdlib>

namespace extensa {

[[noreturn]] inline void panic_at(const char* expr, const char* file, int line, const char* msg) {
    if (msg != nullptr) {
        std::fprintf(stderr, "[EXTENSA PANIC] %s:%d: assertion `%s` failed: %s\n", file, line, expr, msg);
    } else {
        std::fprintf(stderr, "[EXTENSA PANIC] %s:%d: assertion `%s` failed\n", file, line, expr);
    }
    std::fflush(stderr);
    std::abort();
}

}  // namespace extensa

#define EXTENSA_ASSERT(cond) \
    do { \
        if (!(cond)) [[unlikely]] { \
            ::extensa::panic_at(#cond, __FILE__, __LINE__, nullptr); \
        } \
    } while (0)

#define EXTENSA_ASSERT_MSG(cond, msg) \
    do { \
        if (!(cond)) [[unlikely]] { \
            ::extensa::panic_at(#cond, __FILE__, __LINE__, (msg)); \
        } \
    } while (0)
