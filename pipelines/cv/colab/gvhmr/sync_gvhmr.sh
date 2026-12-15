#!/bin/bash
# Pull finished GVHMR clip outputs from the Colab VM incrementally (VM may be reclaimed).
C=~/.local/bin/colab; S=${S:-gvhmr-bd}
DEST=${DEST:-$(git rev-parse --show-toplevel)/work/gvhmr_out}; mkdir -p "$DEST"
# </dev/null: the read loop below feeds timing.tsv on stdin, and ssh would swallow it
q() { $C "$@" </dev/null 2>&1 | grep -v -E "new version|colab update|silence|^$"; }
while true; do
  q download -s $S /content/out/timing.tsv "$DEST/timing.tsv" >/dev/null
  if [ -f "$DEST/timing.tsv" ]; then
    while IFS=$'\t' read -r n fps rc secs; do
      [ -z "$n" ] && continue
      [ -f "$DEST/$n/.done" ] && continue
      q ssh -s $S -- "mkdir -p /content/pack && cd /content/out && tar -cf /content/pack/$n.tar $n" >/dev/null
      if q download -s $S /content/pack/$n.tar "$DEST/$n.tar" | grep -q -i error; then continue; fi
      tar -xf "$DEST/$n.tar" -C "$DEST" && rm -f "$DEST/$n.tar" && touch "$DEST/$n/.done" && echo "pulled $n rc=$rc ${secs}s"
    done < "$DEST/timing.tsv"
  fi
  if q ssh -s $S -- "grep -c すべて終わった /content/run.log" | grep -q '^1'; then
    # count only this run's clips (DEST may hold earlier clips with .done)
    n_local=$(cut -f1 "$DEST/timing.tsv" | while read -r n; do [ -n "$n" ] && [ -f "$DEST/$n/.done" ] && echo; done | wc -l | tr -d ' ')
    n_remote=$(wc -l < "$DEST/timing.tsv" | tr -d ' ')
    [ "$n_local" -ge "$n_remote" ] && { echo "ALL DONE $n_local"; break; }
  fi
  sleep 60
done
