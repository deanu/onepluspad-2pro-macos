// SPDX-License-Identifier: MIT
#pragma once
#include <string.h>

// A null list means absent. An explicit empty list must never select the desktop.
static inline bool sm8750SelectNative(const char *mode, const char *names, const char *process)
{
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
    const size_t length = end - start;
    if (!length || length >= 31) return false;
    for (const char *c = start; c < end; ++c)
      if (*c <= ' ' || *c == '/' || *c == '=') return false;
    if (length == strlen(process) && !strncmp(start, process, length)) match = true;
    if (!*p) return match;
    ++p;
  }
}
