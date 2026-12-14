// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Policy for automatically showing macOS's Accessibility Keyboard when neither
// the magnetic cover nor an external physical keyboard is attached.
enum ErhaiOskAction {
    ERHAI_OSK_NONE = 0,
    ERHAI_OSK_SHOW = 1,
    ERHAI_OSK_HIDE = 2,
};

typedef struct {
    bool initialized;
    bool coverAttached;
    unsigned externalCount;
    bool lastHasKeyboard;
} ErhaiOskPolicy;

typedef struct {
    enum ErhaiOskAction action;
    bool hasKeyboard;
    const char *reason;
} ErhaiOskDecision;

static inline void erhai_osk_init(ErhaiOskPolicy *p) {
    memset(p, 0, sizeof(*p));
}

static inline bool erhai_osk_streq(const char *a, const char *b) {
    return a && b && strcmp(a, b) == 0;
}

// Classify a keyboard-capable IOHIDDevice (usage page 0x01, usage 0x06). The tablet's own HID services publish Built-In
// (the pogo cover's keyboard is tracked through ErhaiKeyboard's erhai-keyboard-attached instead), and software keyboards must
// not hide the on-screen keyboard: only real external USB and Bluetooth keyboards count.
static inline bool erhai_osk_is_external_keyboard(bool builtIn,
                                                  uint32_t vendorId,
                                                  uint32_t productId,
                                                  const char *transport,
                                                  bool hasKeyboardUsage) {
    if (!hasKeyboardUsage || builtIn) return false;
    // The same cover paired over Bluetooth uses a non-Serial transport and counts.
    if (vendorId == 0x22d9u && productId == 0x3869u && erhai_osk_streq(transport, "Serial")) return false;
    return !erhai_osk_streq(transport, "Virtual");
}

static inline ErhaiOskDecision erhai_osk_evaluate(ErhaiOskPolicy *p,
                                                  bool coverAttached,
                                                  unsigned externalCount,
                                                  bool oskEnabled,
                                                  bool switchControlActive) {
    p->coverAttached = coverAttached;
    p->externalCount = externalCount;
    const bool hasKeyboard = coverAttached || externalCount > 0;
    ErhaiOskDecision out = {ERHAI_OSK_NONE, hasKeyboard, "unchanged"};
    const bool wasInit = p->initialized;
    const bool changed = !wasInit || (hasKeyboard != p->lastHasKeyboard);
    p->initialized = true;
    p->lastHasKeyboard = hasKeyboard;
    if (!changed) return out;

    // Never interfere when Switch Control is active.
    if (switchControlActive) {
        out.reason = "switch-control-active";
        return out;
    }

    if (!hasKeyboard) {
        if (oskEnabled) {
            out.reason = wasInit ? "already-shown" : "startup-already-shown";
            return out;
        }
        out.action = ERHAI_OSK_SHOW;
        out.reason = wasInit ? "keyboard-removed" : "startup-no-keyboard";
        return out;
    }

    if (!oskEnabled) {
        out.reason = wasInit ? "already-hidden" : "startup-already-hidden";
        return out;
    }
    out.action = ERHAI_OSK_HIDE;
    out.reason = wasInit ? "keyboard-present" : "startup-keyboard-present";
    return out;
}

#ifdef __cplusplus
}
#endif
