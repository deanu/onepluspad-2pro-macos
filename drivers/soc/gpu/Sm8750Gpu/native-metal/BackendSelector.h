// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#include <string.h>

// Validate a comma-separated process list (non-empty, <255 chars, each entry 1..30 printable
// chars without '/', '=', or control chars).
static inline bool sm8750ValidateBackendList(const char *names)
{
  if (!names || !*names || strlen(names) >= 255) return false;
  const char *p = names;
  for (;;) {
    while (*p == ' ') ++p;
    const char *start = p;
    while (*p && *p != ',') ++p;
    const char *end = p;
    while (end > start && end[-1] == ' ') --end;
    const size_t length = (size_t)(end - start);
    if (!length || length >= 31) return false;
    for (const char *c = start; c < end; ++c)
      if (*c <= ' ' || *c == '/' || *c == '=') return false;
    if (!*p) return true;
    ++p;
  }
}

// A null list means absent. An explicit empty list must never select the desktop.
static inline bool sm8750SelectNative(const char *mode, const char *names, const char *process)
{
  if (!mode) return false;
  const bool native = !strcmp(mode, "native");
  if (!native && strcmp(mode, "hybrid")) return false;
  if (!names) return native;
  if (!process || !*process || !strcmp(process, "WindowServer")) return false;
  if (strlen(names) >= 255) return false;

  // Legacy native + list is scoped too. Validate the entire list before accepting a match.
  bool match = false;
  const char *p = names;
  for (;;) {
    while (*p == ' ') ++p;
    const char *start = p;
    while (*p && *p != ',') ++p;
    const char *end = p;
    while (end > start && end[-1] == ' ') --end;
    const size_t length = (size_t)(end - start);
    if (!length || length >= 31) return false;
    for (const char *c = start; c < end; ++c)
      if (*c <= ' ' || *c == '/' || *c == '=') return false;
    if (length == strlen(process) && !strncmp(start, process, length)) match = true;
    if (!*p) return match;
    ++p;
  }
}

// Parse a runtime sysctl spec ("native", "turnip", "hybrid:proc1,proc2", "native:proc1,proc2")
// into validated mode + optional process list. Rejects malformed specs without mutating outputs.
static inline bool sm8750ParseBackendSpec(const char *spec,
                                          char *outMode, size_t modeCap,
                                          char *outNames, size_t namesCap,
                                          bool *outHasNames)
{
  if (!spec || !outMode || modeCap < 8 || !outNames || namesCap < 2 || !outHasNames) return false;
  const char *colon = strchr(spec, ':');
  char modeBuf[16] = {};
  const size_t modeLen = colon ? (size_t)(colon - spec) : strlen(spec);
  if (modeLen == 0 || modeLen >= sizeof(modeBuf) || modeLen >= modeCap) return false;
  memcpy(modeBuf, spec, modeLen);
  modeBuf[modeLen] = '\0';

  if (!strcmp(modeBuf, "turnip")) {
    if (colon) return false;
    memcpy(outMode, modeBuf, modeLen + 1);
    outNames[0] = '\0';
    *outHasNames = false;
    return true;
  }
  const bool isNative = !strcmp(modeBuf, "native");
  const bool isHybrid = !strcmp(modeBuf, "hybrid");
  if (!isNative && !isHybrid) return false;

  if (!colon) {
    if (isHybrid) return false;  // hybrid requires an explicit process list
    memcpy(outMode, modeBuf, modeLen + 1);
    outNames[0] = '\0';
    *outHasNames = false;
    return true;
  }

  const char *list = colon + 1;
  const size_t listLen = strlen(list);
  if (listLen >= namesCap || !sm8750ValidateBackendList(list)) return false;
  memcpy(outMode, modeBuf, modeLen + 1);
  memcpy(outNames, list, listLen + 1);
  *outHasNames = true;
  return true;
}

// Format active mode + optional list into a human-readable sysctl string.
static inline size_t sm8750FormatBackendSpec(const char *mode, const char *names, bool hasNames,
                                             char *outBuf, size_t bufCap)
{
  if (!outBuf || bufCap == 0) return 0;
  const char *effMode = (mode && *mode) ? mode : "turnip";
  const size_t mLen = strlen(effMode);
  if (!hasNames || !names || !*names) {
    const size_t n = mLen < (bufCap - 1) ? mLen : (bufCap - 1);
    memcpy(outBuf, effMode, n);
    outBuf[n] = '\0';
    return n;
  }
  const size_t lLen = strlen(names);
  if (mLen + 1 + lLen >= bufCap) {
    const size_t n = mLen < (bufCap - 1) ? mLen : (bufCap - 1);
    memcpy(outBuf, effMode, n);
    outBuf[n] = '\0';
    return n;
  }
  memcpy(outBuf, effMode, mLen);
  outBuf[mLen] = ':';
  memcpy(outBuf + mLen + 1, names, lLen + 1);
  return mLen + 1 + lLen;
}
