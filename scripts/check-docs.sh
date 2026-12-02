#!/bin/sh
# Docs gate for an RFC-stage repo (no code yet). Run locally via .claude/t4.json
# "verify" and in CI as the `docs` job — one script, two callers, so they can't drift.
#
# Checks:
#   1. every relative markdown link in a tracked *.md resolves to a file or directory
#   2. no unfilled bootstrap placeholder (<PLACEHOLDER>, <ORG>/<REPO>) in tracked docs
#   3. every hook command registered in .claude/settings.json resolves to a file
# .claude/hooks/ is excluded from 1-2: it holds verbatim copies of upstream skill text.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
status=0

files="$(git ls-files -co --exclude-standard -- '*.md' ':!.claude/hooks/')"

# 1. relative links: [text](target) where target is not a URL or an anchor
broken="$(for f in $files; do
  grep -o '\]([^)#][^)]*)' "$f" 2>/dev/null | sed 's/^](//; s/)$//; s/#.*$//; s/ .*$//' |
  while IFS= read -r t; do
    case "$t" in http://*|https://*|mailto:*|'') continue ;; esac
    [ -e "$(dirname "$f")/$t" ] || echo "broken link: $f -> $t"
  done
done)"
if [ -n "$broken" ]; then
  printf '%s\n' "$broken" >&2
  status=1
fi

# 2. unfilled placeholders (same file set as check 1)
if grep -nE '<PLACEHOLDER>|<ORG>/<REPO>' $files >&2; then
  echo "unfilled bootstrap placeholder (above)" >&2
  status=1
fi

# 3. registered hook commands exist
for h in $(grep -o 'run-hook.cmd\\" [a-z0-9-]*' .claude/settings.json | sed 's/.* //'); do
  if [ ! -f ".claude/hooks/$h" ]; then
    echo "settings.json registers missing hook: $h" >&2
    status=1
  fi
done

[ "$status" -eq 0 ] && echo "check-docs: ok"
exit "$status"
