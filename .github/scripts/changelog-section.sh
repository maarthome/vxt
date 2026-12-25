#!/usr/bin/env bash
# Print the body of the `## <version>` section of a changelog: the lines after that heading up to
# the next `## ` heading, without leading and trailing blank lines. Prints nothing (and exits 0)
# when the file or the section is missing. A heading may carry more after the version
# (`## 0.2.0 - 2026-12-10`).
#
# Usage: changelog-section.sh <version> [changelog, default CHANGELOG.md]
set -euo pipefail

version=${1:?usage: changelog-section.sh <version> [changelog]}
changelog=${2:-CHANGELOG.md}
[ -f "$changelog" ] || exit 0

awk -v heading="## $version" '
  /^## / {
    if (inside) exit
    inside = ($0 == heading || index($0, heading " ") == 1)
    next
  }
  inside {
    if ($0 ~ /^[[:space:]]*$/) { blank++; next }
    if (printed) for (i = 0; i < blank; i++) print ""
    blank = 0
    printed = 1
    print
  }
' "$changelog"
